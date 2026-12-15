"""Install as src/oceanmes/runtime.py in capsule-jetson (see installer).

Device-initiated controls, on-demand live previews, and a durable upload outbox.
No network calls are made from the inference thread.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
import uuid

from .client import OceanMesClient, OceanMesResponseError
from .models import InspectionManifest, ModelIdentity


class SampleUnavailable(ValueError):
    """The camera has no fresh, nonempty inspection to record."""


class RuntimeBridge:
    def __init__(self, settings, event_log, *, stats, start, stop, snapshot, model_path):
        self.settings = settings
        self.event_log = event_log
        self.stats = stats
        self.start_inference = start
        self.stop_inference = stop
        self.snapshot = snapshot
        self.model_path = model_path
        self.root = Path(os.getenv('OCEANMES_OUTBOX', '/app/data/oceanmes/outbox'))
        self.stop_event = threading.Event()
        self.threads = []
        self.lock = threading.Lock()
        self.last_error = None
        self.upload_status = 'idle'
        self.preview_until = 0
        self.model = None
        self.last_capture = 0
        self.ack = None
        self.capture_lock = threading.Lock()
        self.done = {}

    def start(self):
        if not self.settings.enabled:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self.root.chmod(0o700)
        path = self.root / 'commands.json'
        if path.exists():
            self.done = json.loads(path.read_text())
        self.stop_event.clear()
        for target, name in [(self._runtime_loop, 'mes-runtime'), (self._upload_loop, 'mes-outbox')]:
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self.threads.append(thread)

    def stop(self):
        self.stop_event.set()
        for thread in self.threads:
            thread.join(timeout=self.settings.connect_timeout_seconds + self.settings.read_timeout_seconds + 2)

    def _emit_error(self, where, exc):
        # Transport errors contain status/code, never request headers or keys.
        message = f'{where}: {exc}'[:400]
        with self.lock:
            self.last_error = message
        self.event_log.emit('oceanmes_runtime_error', detail=message, error_type=type(exc).__name__)

    def telemetry(self):
        source = self.stats()
        keys = ('runtime_state', 'status', 'fps', 'capsule_count', 'defect_count')
        output = {k: source.get(k) for k in keys}
        camera_keys = ('camera_index', 'camera_label', 'status', 'fps', 'capsule_count', 'defect_count', 'frame_time')
        output['cameras'] = [{k: c.get(k) for k in camera_keys} for c in source.get('cameras', [])[:2]]
        with self.lock:
            output['last_error'] = self.last_error
            output['upload_status'] = self.upload_status
        output['upload_queue'] = len(list(self.root.glob('*.manifest.json')))
        output['model_name'] = Path(self.model_path()).stem
        return output

    def _remember(self, ack):
        self.done[ack['command_id']] = ack
        self.done = dict(list(self.done.items())[-256:])
        temp = self.root / 'commands.tmp'
        temp.write_text(json.dumps(self.done))
        temp.replace(self.root / 'commands.json')
        self.ack = ack

    def execute(self, command, client):
        command_id = str(uuid.UUID(command['command_id']))
        if command_id in self.done:
            self.ack = self.done[command_id]
            return
        ack = {'command_id': command_id, 'state': 'completed', 'message': ''}
        try:
            action = command['action']
            if action == 'start':
                self.start_inference('mes_remote_start')
                ack['message'] = 'Inference start requested; check live camera status.'
            elif action == 'stop':
                self.stop_inference('mes_remote_stop')
                ack['message'] = 'Inspection stopped; heartbeat remains active.'
            elif action == 'capture':
                camera = command.get('camera_index', 0)
                if type(camera) is not int or camera not in (0, 1):
                    raise ValueError('Unsupported camera index.')
                self.capture(client, camera=camera, inspection_id=command_id)
                ack['message'] = 'Sample queued for upload.'
            else:
                raise ValueError('Unsupported command.')
        except Exception as exc:
            ack.update(state='failed', message=str(exc)[:400])
        self._remember(ack)
        self.event_log.emit('oceanmes_command', **ack)

    def capture(self, client, *, camera=0, inspection_id=None):
        with self.capture_lock:
            identity = str(uuid.UUID(inspection_id)) if inspection_id else str(uuid.uuid4())
            ready = self.root / f'{identity}.manifest.json'
            if ready.exists():
                return
            queued = list(self.root.glob('*.jpg'))
            queued_bytes = 0
            for queued_image in queued:
                try:
                    queued_bytes += queued_image.stat().st_size
                except FileNotFoundError:
                    pass  # the uploader just finished this file
            if len(queued) >= 128 or queued_bytes >= 512 * 1024 * 1024:
                raise ValueError('Upload storage limit reached; restore connection or review rejected samples.')
            configuration = client.get_configuration()
            try:
                shot = self.snapshot(camera, False)
            except ValueError as exc:
                raise SampleUnavailable(str(exc)) from exc
            if shot['capsule_count'] < 1:
                raise SampleUnavailable('No capsules detected; no inspection sample created.')
            if self.model is None:
                self.model = ModelIdentity.from_file(self.model_path())
            path = self.root / f'{identity}.jpg'
            temp_image = path.with_suffix('.tmp')
            temp_image.write_bytes(shot['jpeg'])
            temp_image.replace(path)
            try:
                manifest = InspectionManifest.build(
                    evidence_path=path, configuration=configuration,
                    result='defective' if shot['defect_count'] else 'normal',
                    capsule_count=shot['capsule_count'], defect_count=shot['defect_count'],
                    max_defect_confidence_percentage=shot['confidence'], camera_count=1,
                    camera_summaries=None, model=self.model,
                    edge_software_version=self.settings.edge_software_version,
                    inspection_unix_seconds=int(shot['captured_at']),
                    capture_unix_seconds=int(shot['captured_at']), edge_inspection_id=identity,
                )
                temporary = ready.with_suffix('.tmp')
                temporary.write_bytes(manifest.canonical_bytes())
                temporary.replace(ready)
            except Exception:
                path.unlink(missing_ok=True)
                raise
            self.last_capture = time.monotonic()
            self.event_log.emit('oceanmes_sample_queued', edge_inspection_id=identity)

    def _runtime_loop(self):
        with OceanMesClient(self.settings) as client:
            next_poll = 0
            while not self.stop_event.is_set():
                now = time.monotonic()
                if now >= next_poll:
                    next_poll = now + 3
                    try:
                        ack = self.ack
                        response = client._request('post', '/api/edge/v1/runtime', json={'telemetry': self.telemetry(), 'ack': ack})
                        payload = client._success_payload(response, accepted={200})
                        with self.lock:
                            if self.last_error and self.last_error.startswith('runtime:'):
                                self.last_error = None
                        if self.ack is ack:
                            self.ack = None
                        self.preview_until = float(payload.get('preview_until') or 0)
                        if payload.get('command'):
                            self.execute(payload['command'], client)
                    except Exception as exc:
                        self._emit_error('runtime', exc)
                        next_poll = time.monotonic() + 30
                if self.preview_until > time.time():
                    for camera in (0, 1):
                        try:
                            shot = self.snapshot(camera, True)
                            response = client._request('post', f'/api/edge/v1/preview/{camera}', data=shot['jpeg'],
                                headers={'Content-Type': 'image/jpeg', 'X-Capture-Unix-Seconds': str(shot['captured_at'])})
                            client._success_payload(response, accepted={200})
                            with self.lock:
                                if self.last_error and self.last_error.startswith('preview:'):
                                    self.last_error = None
                        except ValueError:
                            pass  # idle, missing camera, or no fresh inference result
                        except Exception as exc:
                            self._emit_error('preview', exc)
                self.stop_event.wait(1)

    def _upload_loop(self):
        delay = 2
        with OceanMesClient(self.settings) as client:
            while not self.stop_event.is_set():
                # A five-minute sample is independent of the runtime control poll.
                if time.monotonic() - self.last_capture >= 300 and self.stats().get('status') == 'running':
                    try:
                        self.capture(client)
                    except SampleUnavailable as exc:
                        with self.lock:
                            self.upload_status = 'waiting_for_sample'
                        self.event_log.emit('oceanmes_sample_skipped', detail=str(exc))
                        self.last_capture = time.monotonic() - 240
                    except Exception as exc:
                        self._emit_error('scheduled sample', exc)
                        self.last_capture = time.monotonic() - 240  # retry in one minute
                failed = False
                for path in sorted(self.root.glob('*.manifest.json')):
                    if self.stop_event.is_set():
                        break
                    image = path.with_name(path.name.replace('.manifest.json', '.jpg'))
                    try:
                        manifest = InspectionManifest(payload=json.loads(path.read_text()), evidence_path=image)
                        with self.lock:
                            self.upload_status = 'uploading'
                        client.upload_inspection(manifest)
                        path.unlink()
                        image.unlink(missing_ok=True)
                        delay = 2
                        with self.lock:
                            self.upload_status = 'delivered'
                            self.last_error = None
                    except OceanMesResponseError as exc:
                        if not exc.retryable:
                            # 410 is an explicit deletion; other permanent failures
                            # retain exact payload/media for investigation, off queue.
                            if exc.status_code == 410:
                                path.unlink(missing_ok=True)
                                image.unlink(missing_ok=True)
                            else:
                                path.replace(path.with_suffix('.rejected'))
                            self._emit_error('sample rejected', exc)
                            with self.lock:
                                self.upload_status = 'rejected'
                            continue
                        self._emit_error('upload', exc)
                        failed = True
                        break
                    except Exception as exc:
                        self._emit_error('upload', exc)
                        failed = True
                        break
                if failed:
                    with self.lock:
                        self.upload_status = 'retrying'
                    self.stop_event.wait(delay)
                    delay = min(60, delay * 2)
                else:
                    self.stop_event.wait(2)

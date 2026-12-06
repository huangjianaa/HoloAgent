"""Spatial graph over the active simulation scene.

The PLY scan supplies geometry and coordinates. It does not contain object
category labels, so semantic object nodes are added only when the scene source
actually supplies them; geometry is never relabelled as a detected object.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import hashlib
import math
import os
import re
from pathlib import Path
import threading
from typing import Any

import numpy as np

from scene import SCENE, occupied
from ply_utils import read_xyz_bounds

SEMANTIC_TARGET_PREFIX = 'scene_object__'
DEFAULT_CLIP_MODEL_ID = (
    f"{os.getenv('CLIP_MODEL', 'xlm-roberta-base-ViT-B-32')}:"
    f"{os.getenv('CLIP_PRETRAINED', 'laion5b_s13b_b90k')}"
)


def _normalise(text: str) -> str:
    return re.sub(r'[\s，。！？、：；,.!?;:（）()\[\]{}]+', '', str(text).casefold())


def _alias_matches(text: str, alias: str) -> bool:
    alias = str(alias).casefold().strip()
    if not alias:
        return False
    if re.search(r'[\u3400-\u9fff]', alias):
        return _normalise(alias) in _normalise(text)
    return re.search(rf'(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])', str(text).casefold()) is not None


def _transform(point: list[float], matrix: list[list[float]]) -> list[float]:
    x, y, z = map(float, point)
    v = [x, y, z, 1.0]
    out = [sum(float(matrix[r][c]) * v[c] for c in range(4)) for r in range(4)]
    if abs(out[3]) < 1e-9:
        raise ValueError('HMSG 坐标变换得到无效齐次坐标。')
    return [out[i] / out[3] for i in range(3)]


class HMSGSceneGraph:
    """Small HMSG-shaped graph index, queried by object, room and graph edges."""

    def __init__(self, scene: dict[str, Any] = SCENE, *, memory_path: Path | None = None,
                 official_graph_path: str | Path | None = None):
        self.scene = scene
        self.matrix = scene['coordinate_transform']['matrix']
        self.memory_path = Path(memory_path) if memory_path else None
        self.embedding_model_id = os.getenv('CLIP_MODEL_ID', DEFAULT_CLIP_MODEL_ID)
        self._lock = threading.RLock()
        self.rooms = {r['id']: r for r in scene['rooms']}
        self.objects = {obj['id']: obj for obj in scene.get('semantic_objects', [])}
        physical = {obj['id'] for obj in scene['objects']}
        for node in self.objects.values():
            missing = set(node.get('geometry_ids', [])) - physical
            if missing:
                raise ValueError(f"场景图节点 {node['id']} 缺少场景几何: {sorted(missing)}")
        self.edges = []
        self.nodes = {
            'building': {'id': 'building', 'type': 'building', 'name': scene['name']},
            'floor_0': {'id': 'floor_0', 'type': 'floor', 'name': '一层'},
        }
        self.views: dict[str, dict[str, Any]] = {}
        self.edges.append({'source': 'building', 'target': 'floor_0', 'relation': 'contains'})
        scan_area = {
            'id': 'scan_area', 'name': '扫描区域', 'en': 'Scanned Area',
            'aliases': ['扫描场景', '场地'],
        }
        self.rooms.setdefault('scan_area', scan_area)
        for room in self.rooms.values():
            node_id = 'room__' + room['id']
            self.nodes[node_id] = {'id': node_id, 'type': 'room', **room}
            self.edges.append({'source': 'floor_0', 'target': node_id, 'relation': 'contains'})
        self.waypoints = scene.get('waypoints', {})
        for waypoint_id, waypoint in self.waypoints.items():
            node_id = 'waypoint__' + waypoint_id
            self.nodes[node_id] = {'id': node_id, 'type': 'waypoint', **waypoint}
            self.edges.append({'source': 'floor_0', 'target': node_id, 'relation': 'contains'})
        self.parent_objects = {
            parent['id']: parent for parent in scene.get('semantic_parents', [])
        }
        for parent in self.parent_objects.values():
            node_id = 'object__' + parent['id']
            self.nodes[node_id] = {'id': node_id, 'type': 'object', **parent}
            room_id = parent.get('room_id')
            if room_id in self.rooms:
                self.edges.append({'source': 'room__' + room_id, 'target': node_id, 'relation': 'contains'})
        for obj in self.objects.values():
            node_id = 'object__' + obj['id']
            self.nodes[node_id] = {'id': node_id, 'type': 'object', **obj}
            room_id = obj.get('room_id')
            if room_id in self.rooms:
                self.edges.append({'source': 'room__' + room_id, 'target': node_id, 'relation': 'contains'})
            if obj.get('parent_id'):
                self.edges.append({'source': node_id, 'target': 'object__' + obj['parent_id'],
                                   'relation': obj.get('relation', 'related_to')})
        self._blocked = None
        self._load_persistent_objects()
        official_path = official_graph_path or os.getenv('FSR_HMSG_PATH')
        if official_path and not (scene.get('gaussians') and not self.waypoints):
            self.load_official_hmsg(official_path)

    def _load_persistent_objects(self) -> None:
        """Restore only validated semantic observations for this exact scene."""
        if self.memory_path is None:
            return
        try:
            payload = json.loads(self.memory_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return
        if (not isinstance(payload, dict)
                or payload.get('schema_version') != 1
                or payload.get('scene_id') != self.scene.get('id')
                or payload.get('scene_version') != self.scene.get('gaussians', {}).get('source_sha256')
                or payload.get('coordinate_transform') != self.scene['coordinate_transform']):
            return
        embeddings_compatible = payload.get('embedding_model_id') == self.embedding_model_id
        objects = payload.get('objects')
        if not isinstance(objects, list):
            return
        for view in payload.get('views', []):
            if not isinstance(view, dict):
                continue
            try:
                restored_view = self.add_view_observation(
                    robot_pose_map=view['robot_pose_map'], timestamp=view['timestamp'],
                    frame_sha256=view.get('frame_sha256'), frame_image=view.get('frame_image'),
                    query=view.get('query', ''), view_id=view.get('id'), persist=False,
                    clip_embedding=view.get('clip_embedding') if embeddings_compatible else None,
                    exploration=view.get('exploration'),
                    observation_count=int(view.get('observation_count', 1)),
                    first_seen_at=view.get('first_seen_at'))
                restored_view['queries'] = list(view.get('queries', []))[-16:]
            except (KeyError, TypeError, ValueError):
                continue
        for stored in objects:
            if not isinstance(stored, dict) or stored.get('source') != 'virtual_rgbd_vlm':
                continue
            try:
                evidence = stored.get('evidence', {})
                if isinstance(evidence, dict) and not embeddings_compatible:
                    evidence = dict(evidence)
                    observations = evidence.get('observations', [])
                    evidence['observations'] = [
                        {key: value for key, value in item.items()
                         if key not in {'clip_embedding', 'embedding_model_id'}}
                        for item in observations if isinstance(item, dict)]
                self.add_detected_object(
                    object_id=str(stored['id']), name=str(stored['name']),
                    category=str(stored['category']), position=stored['position'],
                    aliases=stored.get('aliases', []), confidence=float(stored['confidence']),
                    evidence=evidence, persist=False)
                restored = self.objects[str(stored['id'])]
                restored.update({key: stored[key] for key in (
                    'latest_position', 'last_seen_at', 'verification', 'user_corrections') if key in stored})
                if embeddings_compatible and isinstance(stored.get('clip_embedding'), list):
                    restored['clip_embedding'] = stored['clip_embedding']
                    restored['embedding_model_id'] = self.embedding_model_id
                if isinstance(evidence, dict):
                    # Keep the model-compatibility filtering above. Restoring the
                    # original payload here would reintroduce stale feature vectors.
                    restored['evidence'] = evidence
                verification = restored.get('verification')
                if isinstance(verification, dict):
                    self._add_verification_edges(str(stored['id']), verification)
                self._add_user_correction_edges(str(stored['id']))
            except (KeyError, TypeError, ValueError):
                continue

    def load_official_hmsg(self, graph_path: str | Path) -> dict[str, Any]:
        """Import a read-only official OVO/HMSG graph into the navigation index."""
        graph_path = Path(graph_path)
        if not graph_path.is_dir():
            raise FileNotFoundError(f'官方 HMSG 目录不存在：{graph_path}')
        imported = 0
        with self._lock:
            # FsrVlnClient's default inverse switch-axis transform maps the
            # official Y-up graph back to ROS map (Z-up): (x,y,z)->(x,-z,y).
            to_map = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
            for json_path in sorted((graph_path / 'objects').glob('*.json')):
                metadata = json.loads(json_path.read_text(encoding='utf-8'))
                official_id = str(metadata.get('object_id') or json_path.stem)
                official_room = str(metadata.get('room_id') or '_'.join(official_id.split('_')[:2]))
                internal_room = 'fsr_' + official_room
                if internal_room not in self.rooms:
                    room = {
                        'id': internal_room,
                        'name': metadata.get('room_name') or f'OVO 房间 {official_room}',
                        'en': f'OVO room {official_room}',
                        'aliases': ['扫描区域', official_room, 'room_' + official_room.split('_')[-1]],
                    }
                    self.rooms[internal_room] = room
                    self.nodes['room__' + internal_room] = {
                        'id': 'room__' + internal_room, 'type': 'room', **room}
                    self.edges.append({'source': 'floor_0', 'target': 'room__' + internal_room,
                                       'relation': 'contains'})
                minimum, maximum = read_xyz_bounds(json_path.with_suffix('.ply'))
                center_hmsg = (minimum + maximum) / 2
                center_map = (to_map @ center_hmsg).tolist()
                object_id = 'fsr_' + official_id
                if object_id in self.objects:
                    continue
                name = str(metadata.get('name') or metadata.get('label') or official_id)
                obj = {
                    'id': object_id, 'name': name, 'category': name,
                    'aliases': list(dict.fromkeys([name, official_id])),
                    'position': center_map, 'latest_position': center_map,
                    'room_id': internal_room, 'source': 'official_ovo_hmsg',
                    'confidence': None, 'observation_count': 0, 'last_seen_at': None,
                    'verification': None,
                    'evidence': {
                        'official_object_id': official_id,
                        'official_graph_path': str(graph_path),
                        'source': 'official OVO/HMSG; synthetic flyfield RGB-D',
                        'requires_fresh_visual_verification': True,
                    },
                }
                self.objects[object_id] = obj
                self.nodes['object__' + object_id] = {
                    'id': 'object__' + object_id, 'type': 'object', **obj}
                self.edges.append({'source': 'room__' + internal_room,
                                   'target': 'object__' + object_id, 'relation': 'contains'})
                imported += 1
            self.official_graph = {
                'path': str(graph_path), 'object_count': imported,
                'coordinate_transform': 'official Y-up HMSG to ROS map: (x,y,z)->(x,-z,y)',
                'read_only': True,
            }
        if not imported:
            raise ValueError(f'官方 HMSG 没有可导入的有效对象：{graph_path}')
        return self.official_graph

    def _persist_dynamic_objects(self) -> None:
        if self.memory_path is None:
            return
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        objects = [obj for obj in self.objects.values()
                   if obj.get('source') == 'virtual_rgbd_vlm']
        payload = {
            'schema_version': 1,
            'scene_version': self.scene.get('gaussians', {}).get('source_sha256'),
            'scene_id': self.scene.get('id'),
            'coordinate_transform': self.scene['coordinate_transform'],
            'embedding_model_id': self.embedding_model_id,
            'updated_at': datetime.now(timezone.utc).isoformat(),
            'objects': objects,
            'views': list(self.views.values())[-200:],
        }
        temporary = self.memory_path.with_suffix(self.memory_path.suffix + '.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.memory_path)

    @staticmethod
    def view_identifier(scene_id: str, pose: list[float]) -> str:
        """Stable ID for a viewpoint, so repeated captures enrich one HMSG node."""
        x, y, _, yaw = map(float, pose)
        key = f'{scene_id}:{x:.1f}:{y:.1f}:{yaw:.2f}'
        return hashlib.sha1(key.encode()).hexdigest()[:16]

    def add_view_observation(self, *, robot_pose_map: list[float], timestamp: float,
                             frame_sha256: str | None, frame_image: str | None,
                             query: str, view_id: str | None = None,
                             clip_embedding: list[float] | None = None,
                             exploration: dict[str, Any] | None = None,
                             persist: bool = True, observation_count: int | None = None,
                             first_seen_at: str | None = None) -> dict[str, Any]:
        """Record a posed HMSG view even when the requested object was not visible."""
        with self._lock:
            pose = list(map(float, robot_pose_map))
            timestamp = float(timestamp)
            if (len(pose) != 4 or not all(math.isfinite(value) for value in pose)
                    or not math.isfinite(timestamp)):
                raise ValueError('HMSG 视角位姿或时间无效。')
            view_id = str(view_id or self.view_identifier(self.scene.get('id', ''), pose))
            existing = self.views.get(view_id, {})
            history = list(existing.get('queries', []))
            if query and query not in history:
                history.append(query[:500])
            embedding = self._validated_embedding(clip_embedding)
            if embedding is None and existing.get('embedding_model_id') == self.embedding_model_id:
                embedding = self._validated_embedding(existing.get('clip_embedding'))
            view = {
                **existing,
                'id': view_id, 'type': 'view',
                'timestamp': timestamp,
                'first_seen_at': first_seen_at or existing.get('first_seen_at') or datetime.now(timezone.utc).isoformat(),
                'last_seen_at': datetime.now(timezone.utc).isoformat(),
                'robot_pose_map': pose,
                'frame_sha256': frame_sha256 or existing.get('frame_sha256'),
                'frame_image': frame_image or existing.get('frame_image'),
                'queries': history[-16:],
                'observation_count': observation_count or int(existing.get('observation_count', 0)) + 1,
                'modality': 'scan_derived_virtual_rgbd',
            }
            if exploration is not None:
                goal_pose = list(map(float, exploration['navigation_goal_map']))
                if len(goal_pose) != 3 or not all(math.isfinite(value) for value in goal_pose):
                    raise ValueError('探索视角的规划位姿无效。')
                view['exploration'] = {
                    'goal_id': str(exploration['goal_id'])[:120],
                    'navigation_goal_map': goal_pose,
                    'estimated_new_points': int(exploration.get('estimated_new_points', 0)),
                    'estimated_visible_points': int(exploration.get('estimated_visible_points', 0)),
                    'coverage_gain': float(exploration.get('coverage_gain', 0.0)),
                    'travel_distance_m': float(exploration.get('travel_distance_m', 0.0)),
                    'nearest_region': exploration.get('nearest_region'),
                    'score': float(exploration.get('score', 0.0)),
                }
                numeric_fields = ('coverage_gain', 'travel_distance_m', 'score')
                if not all(math.isfinite(view['exploration'][key]) for key in numeric_fields):
                    raise ValueError('探索视角的信息增益记录无效。')
            if embedding is not None:
                view['clip_embedding'] = embedding
                view['embedding_model_id'] = self.embedding_model_id
            else:
                view.pop('clip_embedding', None)
                view.pop('embedding_model_id', None)
            self.views.pop(view_id, None)
            self.views[view_id] = view
            node_id = 'view__' + view_id
            self.nodes[node_id] = view
            edge = {'source': 'room__scan_area', 'target': node_id, 'relation': 'contains'}
            if edge not in self.edges:
                self.edges.append(edge)
            while len(self.views) > 200:
                oldest_id = next(iter(self.views))
                self.views.pop(oldest_id, None)
                old_node = 'view__' + oldest_id
                self.nodes.pop(old_node, None)
                self.edges = [edge for edge in self.edges
                              if edge['source'] != old_node and edge['target'] != old_node]
            if persist:
                self._persist_dynamic_objects()
            return view

    @staticmethod
    def _validated_embedding(value: Any) -> list[float] | None:
        if not isinstance(value, (list, tuple)) or not value:
            return None
        try:
            vector = [float(item) for item in value]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(item) for item in vector):
            return None
        norm = math.sqrt(sum(item * item for item in vector))
        if norm <= 1e-12:
            return None
        return [item / norm for item in vector]

    @staticmethod
    def _public_evidence(evidence: Any) -> Any:
        if not isinstance(evidence, dict):
            return evidence
        result = dict(evidence)
        observations = evidence.get('observations')
        if isinstance(observations, list):
            result['observations'] = [
                {key: value for key, value in item.items()
                 if key not in {'clip_embedding', 'embedding_model_id'}}
                for item in observations if isinstance(item, dict)]
        return result

    @staticmethod
    def _public_view(view: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in view.items()
                if key not in {'clip_embedding', 'embedding_model_id'}}

    def find_object_association(self, *, category: str, position: list[float],
                                clip_embedding: list[float] | None = None) -> dict[str, Any] | None:
        """Associate a detection conservatively by category, space and appearance."""
        with self._lock:
            candidates = []
            for obj in self.objects.values():
                if obj.get('source') != 'virtual_rgbd_vlm':
                    continue
                observed = str(obj.get('category', '')).casefold()
                current = str(category).casefold()
                if not (observed and current and (
                        observed == current or observed in current or current in observed)):
                    continue
                distance = math.dist(obj['position'][:2], position[:2])
                candidates.append((distance, obj))
            if not candidates:
                return None
            distance, nearest = min(candidates, key=lambda item: item[0])
            if distance < .45:
                return {'object': nearest, 'method': 'category_and_spatial',
                        'score': None, 'distance_m': distance}

            query = self._validated_embedding(clip_embedding)
            if query is None:
                return None
            appearance = []
            for distance, obj in candidates:
                if distance > 1.5 or obj.get('embedding_model_id') != self.embedding_model_id:
                    continue
                vector = self._validated_embedding(obj.get('clip_embedding'))
                if vector is None or len(vector) != len(query):
                    continue
                score = sum(left * right for left, right in zip(vector, query))
                appearance.append((score, distance, obj))
            appearance.sort(key=lambda item: item[0], reverse=True)
            if not appearance:
                return None
            score, distance, obj = appearance[0]
            try:
                threshold = float(os.getenv('CLIP_INSTANCE_MIN_SCORE', '.85'))
            except ValueError:
                threshold = .85
            if score < threshold:
                return None
            if len(appearance) > 1 and score - appearance[1][0] < .05:
                return None
            return {'object': obj, 'method': 'category_spatial_and_clip_appearance',
                    'score': score, 'distance_m': distance}

    def add_detected_object(self, *, object_id: str, name: str, category: str,
                            position: list[float], aliases: list[str],
                            confidence: float, evidence: dict[str, Any],
                            persist: bool = True) -> dict[str, Any]:
        """Add a VLM detection projected from a matched virtual RGB-D frame."""
        with self._lock:
            point = list(map(float, position))
            if len(point) != 3 or not all(math.isfinite(value) for value in point):
                raise ValueError('检测目标坐标不是有限的三维 map 坐标。')
            if (not self.scene['bounds'][0] <= point[0] <= self.scene['bounds'][2]
                    or not self.scene['bounds'][1] <= point[1] <= self.scene['bounds'][3]):
                raise ValueError('检测目标坐标落在 PLY 场景边界之外。')
            confidence = float(confidence)
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError('检测置信度必须在 0 到 1 之间。')
            if not object_id or not name or not category:
                raise ValueError('场景图物体 ID、名称和类别不能为空。')

            existing = self.objects.get(object_id)
            supplied = evidence.get('observations') if isinstance(evidence, dict) else None
            if isinstance(supplied, list) and supplied:
                observations = [dict(item) for item in supplied if isinstance(item, dict)][-32:]
                if not observations:
                    observations = []
            else:
                observations = list((existing or {}).get('evidence', {}).get('observations', []))
                observed_at = evidence.get('observed_at') or datetime.now(timezone.utc).isoformat()
                observations.append({**evidence, 'position': point,
                                     'observed_at': observed_at, 'confidence': confidence})
                observations = observations[-32:]
            if not observations:
                observations = [{'position': point, 'observed_at': datetime.now(timezone.utc).isoformat(),
                                 'confidence': confidence}]

            valid_observations = []
            for item in observations:
                try:
                    observed_position = list(map(float, item['position']))
                    observed_confidence = float(item.get('confidence', confidence))
                except (KeyError, TypeError, ValueError):
                    continue
                if (len(observed_position) == 3
                        and all(math.isfinite(value) for value in observed_position)
                        and self.scene['bounds'][0] <= observed_position[0] <= self.scene['bounds'][2]
                        and self.scene['bounds'][1] <= observed_position[1] <= self.scene['bounds'][3]
                        and math.isfinite(observed_confidence) and 0 <= observed_confidence <= 1):
                    valid_observations.append({**item, 'position': observed_position,
                                               'confidence': observed_confidence})
            if not valid_observations:
                raise ValueError('场景图观测记录无有效位置或置信度。')
            valid_observations = valid_observations[-32:]
            feature_observations = []
            for item in valid_observations:
                if item.get('embedding_model_id') != self.embedding_model_id:
                    item.pop('clip_embedding', None)
                    item.pop('embedding_model_id', None)
                    continue
                feature = self._validated_embedding(item.get('clip_embedding'))
                if feature is None:
                    continue
                item['clip_embedding'] = feature
                feature_observations.append(item)
            object_node_id = 'object__' + object_id
            for observation in valid_observations:
                pose = observation.get('robot_pose_map')
                frame_timestamp = observation.get('frame_timestamp')
                if not isinstance(pose, list) or len(pose) != 4 or frame_timestamp is None:
                    continue
                try:
                    pose = [float(value) for value in pose]
                    frame_timestamp = float(frame_timestamp)
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(value) for value in pose + [frame_timestamp]):
                    continue
                view_id = observation.get('view_id')
                view_id = str(view_id or self.view_identifier(self.scene.get('id', ''), pose))
                observation['view_id'] = view_id
                view_node = self.views.get(view_id)
                if view_node is None:
                    view_node = self.add_view_observation(
                        robot_pose_map=pose, timestamp=frame_timestamp,
                        frame_sha256=observation.get('frame_sha256'),
                        frame_image=observation.get('frame_image'),
                        query=str(observation.get('query', '')), view_id=view_id, persist=False)
                view_node_id = 'view__' + str(view_id)
                visible = {'source': view_node_id, 'target': object_node_id, 'relation': 'visually_observes'}
                if visible not in self.edges:
                    self.edges.append(visible)
            weights = [max(.05, item['confidence']) for item in valid_observations]
            total_weight = sum(weights)
            fused = [sum(item['position'][axis] * weight
                         for item, weight in zip(valid_observations, weights)) / total_weight
                     for axis in range(3)]
            latest = valid_observations[-1]
            clip_embedding = None
            if feature_observations:
                feature_dim = len(feature_observations[0]['clip_embedding'])
                compatible_features = [item for item in feature_observations
                                       if len(item['clip_embedding']) == feature_dim]
                feature_weights = [max(.05, item['confidence']) for item in compatible_features]
                feature_total = sum(feature_weights)
                clip_embedding = self._validated_embedding([
                    sum(item['clip_embedding'][axis] * weight
                        for item, weight in zip(compatible_features, feature_weights)) / feature_total
                    for axis in range(feature_dim)])
            if (clip_embedding is None and existing
                    and existing.get('embedding_model_id') == self.embedding_model_id):
                clip_embedding = self._validated_embedding(existing.get('clip_embedding'))
            aliases_seen = list((existing or {}).get('aliases', []))
            aliases_seen.extend([name, category, *aliases])
            verification = (existing or {}).get('verification')
            if (isinstance(verification, dict)
                    and verification.get('status') == 'not_found_at_last_known_pose'):
                latest_view_id = latest.get('view_id')
                verification = {
                    'status': 'observed_again',
                    'checked_at': latest.get('observed_at'),
                    'query': str(latest.get('query', ''))[:500],
                    'view_ids': [latest_view_id] if latest_view_id in self.views else [],
                    'robot_pose_map': latest.get('robot_pose_map'),
                    'reason': '后续视觉观测再次检出该目标。',
                }
            obj = {
                'id': object_id,
                'name': (existing or {}).get('name', name),
                'category': (existing or {}).get('category', category),
                'aliases': list(dict.fromkeys(str(alias) for alias in aliases_seen if str(alias).strip())),
                'position': fused,
                'latest_position': latest['position'],
                'room_id': 'scan_area',
                'source': 'virtual_rgbd_vlm',
                'confidence': sum(item['confidence'] for item in valid_observations) / len(valid_observations),
                'observation_count': len(valid_observations),
                'last_seen_at': latest.get('observed_at'),
                'evidence': {'observations': valid_observations},
                'verification': verification,
            }
            if clip_embedding is not None:
                obj['clip_embedding'] = clip_embedding
                obj['embedding_model_id'] = self.embedding_model_id
            self.objects[object_id] = obj
            node_id = 'object__' + object_id
            self.nodes[node_id] = {'id': node_id, 'type': 'object', **obj}
            edge = {'source': 'room__scan_area', 'target': node_id, 'relation': 'contains'}
            if edge not in self.edges:
                self.edges.append(edge)
            if isinstance(verification, dict):
                self._add_verification_edges(object_id, verification)
            if persist:
                self._persist_dynamic_objects()
            return self.get_object(object_id)

    def _add_verification_edges(self, object_id: str, verification: dict[str, Any]) -> None:
        relation_by_status = {
            'verified': 'visually_confirms',
            'not_found_at_last_known_pose': 'searched_without_match',
            'observed_again': 'visually_reobserves',
        }
        relation = relation_by_status.get(verification.get('status'))
        if relation is None:
            return
        for view_id in verification.get('view_ids', []):
            if view_id not in self.views:
                continue
            edge = {'source': 'view__' + view_id, 'target': 'object__' + object_id,
                    'relation': relation}
            if edge not in self.edges:
                self.edges.append(edge)

    def _add_user_correction_edges(self, object_id: str) -> None:
        obj = self.objects.get(object_id) or {}
        corrections = obj.get('user_corrections') or []
        if not corrections:
            return
        waypoint_id = corrections[-1].get('waypoint_id')
        if waypoint_id not in self.waypoints:
            return
        edge = {'source': 'object__' + object_id,
                'target': 'waypoint__' + waypoint_id,
                'relation': 'user_region_hint'}
        if edge not in self.edges:
            self.edges.append(edge)

    def record_user_correction(self, *, object_id: str, waypoint_id: str | None,
                               note: str, persist: bool = True) -> dict[str, Any]:
        """Persist a textual region hint without treating it as visual evidence."""
        with self._lock:
            obj = self.objects.get(object_id)
            if not obj or obj.get('source') != 'virtual_rgbd_vlm':
                raise KeyError('场景图中不存在可纠正的动态视觉目标。')
            note = str(note).strip()
            if not note:
                raise ValueError('用户纠正内容不能为空。')
            if waypoint_id is not None and waypoint_id not in self.waypoints:
                raise ValueError('用户纠正包含不存在的扫描区域。')
            corrections = list(obj.get('user_corrections') or [])
            corrections.append({
                'recorded_at': datetime.now(timezone.utc).isoformat(),
                'waypoint_id': waypoint_id,
                'note': note[:500],
                'source': 'user_text_clarification',
                'visual_confirmation': False,
            })
            obj['user_corrections'] = corrections[-16:]
            self.nodes['object__' + object_id] = {
                'id': 'object__' + object_id, 'type': 'object', **obj}
            self.edges = [edge for edge in self.edges
                          if not (edge['source'] == 'object__' + object_id
                                  and edge['relation'] == 'user_region_hint')]
            self._add_user_correction_edges(object_id)
            if persist:
                self._persist_dynamic_objects()
            return self.get_object(object_id)

    def record_object_verification(self, *, object_id: str, verified: bool,
                                   view_ids: list[str], query: str,
                                   reason: str = '', persist: bool = True) -> dict[str, Any]:
        """Attach fresh positive or negative visual checks to a remembered object."""
        with self._lock:
            obj = self.objects.get(object_id)
            if not obj or obj.get('source') != 'virtual_rgbd_vlm':
                raise KeyError('场景图中不存在可更新的动态视觉目标。')
            valid_views = list(dict.fromkeys(
                str(view_id) for view_id in view_ids if str(view_id) in self.views))[-4:]
            if not valid_views:
                raise ValueError('目标复核必须关联至少一个已保存的相机视角。')
            checked_at = datetime.now(timezone.utc).isoformat()
            latest_view = self.views[valid_views[-1]]
            verification = {
                'status': 'verified' if verified else 'not_found_at_last_known_pose',
                'checked_at': checked_at,
                'query': str(query)[:500],
                'view_ids': valid_views,
                'robot_pose_map': list(latest_view['robot_pose_map']),
                'reason': str(reason)[:500],
            }
            obj['verification'] = verification
            self.nodes['object__' + object_id] = {'id': 'object__' + object_id,
                                                  'type': 'object', **obj}
            self._add_verification_edges(object_id, verification)
            if persist:
                self._persist_dynamic_objects()
            return self.get_object(object_id)

    def search(self, query: str) -> dict[str, Any]:
        with self._lock:
            return self._search_locked(query)

    def find_waypoints(self, query: str) -> list[dict[str, Any]]:
        """Match explicit navigable regions even when the query also names an object."""
        if not isinstance(query, str) or not query.strip():
            return []
        matches = []
        with self._lock:
            for waypoint_id, waypoint in self.waypoints.items():
                aliases = [waypoint['name'], *waypoint.get('aliases', [])]
                hits = [alias for alias in aliases if _alias_matches(query, alias)]
                if not hits:
                    continue
                center = list(map(float, waypoint['position']))
                matches.append({
                    'kind': 'waypoint', 'object_id': waypoint_id,
                    'target_id': waypoint_id, 'name': waypoint['name'],
                    'center_scene': center, 'center_map': _transform(center, self.matrix),
                    'matched_object_terms': hits,
                })
        return matches

    def _search_locked(self, query: str) -> dict[str, Any]:
        """Retrieve object nodes whose category and optional room/parent match text."""
        if not isinstance(query, str) or not query.strip():
            return {'query': query, 'matches': [], 'ambiguous': False}
        object_matches = []
        for obj in self.objects.values():
            aliases = [obj['name'], obj['category'], *obj.get('aliases', [])]
            hits = [alias for alias in aliases if _alias_matches(query, alias)]
            if not hits:
                continue
            room = self.rooms[obj['room_id']]
            room_hits = [alias for alias in [room['name'], room['en'], *room.get('aliases', [])]
                         if _alias_matches(query, alias)]
            parent = self.parent_objects.get(obj.get('parent_id'))
            parent_hits = [alias for alias in (parent or {}).get('aliases', [])
                           if _alias_matches(query, alias)]
            object_matches.append((obj, room, hits, room_hits, parent_hits))

        matched_rooms = {obj['room_id'] for obj, _, _, room_hits, parent_hits in object_matches
                         if room_hits or parent_hits}
        if matched_rooms:
            object_matches = [entry for entry in object_matches if entry[0]['room_id'] in matched_rooms]
        matches = []
        for obj, room, hits, room_hits, parent_hits in object_matches:
            center_map = _transform(obj['position'], self.matrix)
            matches.append({
                'object_id': obj['id'],
                'target_id': SEMANTIC_TARGET_PREFIX + obj['id'],
                'name': obj['name'],
                'category': obj['category'],
                'room_id': room['id'],
                'room_name': room['name'],
                'center_scene': list(map(float, obj['position'])),
                'center_map': center_map,
                'matched_object_terms': hits,
                'matched_room_terms': room_hits,
                'matched_relation_terms': parent_hits,
                'source': obj.get('source', 'scene_graph'),
                'confidence': obj.get('confidence'),
                'observation_count': obj.get('observation_count', 0),
                'last_seen_at': obj.get('last_seen_at'),
                'verification': obj.get('verification'),
                'user_corrections': list(obj.get('user_corrections') or []),
                'latest_center_map': _transform(obj.get('latest_position', obj['position']), self.matrix),
                'evidence': self._public_evidence(obj.get('evidence')),
                'views': [self._public_view(self.views[item['view_id']])
                          for item in obj.get('evidence', {}).get('observations', [])
                          if item.get('view_id') in self.views],
                'relations': [edge for edge in self.edges
                              if edge['source'] == 'object__' + obj['id']
                              or edge['target'] == 'object__' + obj['id']],
            })
        if not matches:
            # Navigable scan regions are explicit spatial nodes, not detected objects.
            for waypoint_id, waypoint in self.waypoints.items():
                aliases = [waypoint['name'], *waypoint.get('aliases', [])]
                hits = [alias for alias in aliases if _alias_matches(query, alias)]
                if not hits:
                    continue
                center = list(map(float, waypoint['position']))
                matches.append({
                    'kind': 'waypoint', 'object_id': waypoint_id,
                    'target_id': waypoint_id, 'name': waypoint['name'],
                    'room_id': None, 'room_name': None,
                    'center_scene': center, 'center_map': _transform(center, self.matrix),
                    'matched_object_terms': hits, 'relations': [],
                })
        return {'query': query, 'matches': matches, 'ambiguous': len(matches) > 1}

    def get_object(self, object_id: str) -> dict[str, Any] | None:
        with self._lock:
            obj = self.objects.get(object_id)
            if obj is None:
                return None
            room = self.rooms[obj['room_id']]
            return {
                'object_id': obj['id'],
                'target_id': SEMANTIC_TARGET_PREFIX + obj['id'],
                'name': obj['name'],
                'category': obj['category'],
                'room_id': room['id'],
                'room_name': room['name'],
                'center_scene': list(map(float, obj['position'])),
                'center_map': _transform(obj['position'], self.matrix),
                'latest_center_map': _transform(obj.get('latest_position', obj['position']), self.matrix),
                'source': obj.get('source', 'scene_graph'),
                'confidence': obj.get('confidence'),
                'observation_count': obj.get('observation_count', 0),
                'last_seen_at': obj.get('last_seen_at'),
                'verification': obj.get('verification'),
                'user_corrections': list(obj.get('user_corrections') or []),
                'evidence': self._public_evidence(obj.get('evidence')),
                'views': [self._public_view(self.views[item['view_id']])
                          for item in obj.get('evidence', {}).get('observations', [])
                          if item.get('view_id') in self.views],
                'relations': [edge for edge in self.edges
                              if edge['source'] == 'object__' + obj['id']
                              or edge['target'] == 'object__' + obj['id']],
            }

    def fast_retrieve(self, embedding: list[float], top_k: int = 5) -> dict[str, Any]:
        """Rank remembered objects and views by normalized image-text cosine similarity."""
        query_vector = self._validated_embedding(embedding)
        if query_vector is None:
            raise ValueError('CLIP 查询向量无效。')
        top_k = max(1, min(int(top_k), 20))
        with self._lock:
            object_scores = []
            for object_id, obj in self.objects.items():
                if (obj.get('source') != 'virtual_rgbd_vlm'
                        or obj.get('embedding_model_id') != self.embedding_model_id):
                    continue
                vector = self._validated_embedding(obj.get('clip_embedding'))
                if vector is None or len(vector) != len(query_vector):
                    continue
                score = sum(left * right for left, right in zip(vector, query_vector))
                object_scores.append((score, object_id))
            object_scores.sort(reverse=True)
            objects = []
            for score, object_id in object_scores[:top_k]:
                match = self.get_object(object_id)
                if match is None:
                    continue
                match.update(source='clip_fast_match', clip_similarity=score,
                             requires_visual_verification=True)
                objects.append(match)

            view_scores = []
            for view_id, view in self.views.items():
                if view.get('embedding_model_id') != self.embedding_model_id:
                    continue
                vector = self._validated_embedding(view.get('clip_embedding'))
                if vector is None or len(vector) != len(query_vector):
                    continue
                score = sum(left * right for left, right in zip(vector, query_vector))
                view_scores.append((score, view_id))
            view_scores.sort(reverse=True)
            views = []
            for score, view_id in view_scores[:top_k]:
                view = self.views[view_id]
                pose = view['robot_pose_map']
                nearest_region = min(
                    self.waypoints.items(),
                    key=lambda pair: math.dist(pose[:2], pair[1]['position'][:2]),
                    default=(None, None))
                views.append({
                    **self._public_view(view), 'clip_similarity': score,
                    'nearest_region': nearest_region[0],
                })
            return {
                'embedding_model_id': self.embedding_model_id,
                'object_matches': objects, 'view_matches': views,
            }

    def _blocked_cells(self, resolution: float, margin: float) -> tuple[set[tuple[int, int]], tuple[float, float, float, float]]:
        xmin, ymin, xmax, ymax = map(float, self.scene['bounds'])
        width, height = round((xmax - xmin) / resolution), round((ymax - ymin) / resolution)
        blocked: set[tuple[int, int]] = set()
        for obj in self.scene['objects']:
            if not obj.get('collision') or obj.get('kind') == 'floor':
                continue
            x, y, _ = obj['position']
            if obj['shape'] == 'box':
                sx, sy, _ = obj['size']
                ix0 = max(0, math.floor((x - sx / 2 - margin - xmin) / resolution))
                ix1 = min(width - 1, math.floor((x + sx / 2 + margin - xmin) / resolution))
                iy0 = max(0, math.floor((y - sy / 2 - margin - ymin) / resolution))
                iy1 = min(height - 1, math.floor((y + sy / 2 + margin - ymin) / resolution))
                blocked.update((ix, iy) for ix in range(ix0, ix1 + 1) for iy in range(iy0, iy1 + 1))
            else:
                radius = float(obj['radius']) + margin
                ix0 = max(0, math.floor((x - radius - xmin) / resolution))
                ix1 = min(width - 1, math.floor((x + radius - xmin) / resolution))
                iy0 = max(0, math.floor((y - radius - ymin) / resolution))
                iy1 = min(height - 1, math.floor((y + radius - ymin) / resolution))
                blocked.update((ix, iy) for ix in range(ix0, ix1 + 1) for iy in range(iy0, iy1 + 1)
                               if math.hypot(xmin + (ix + .5) * resolution - x,
                                             ymin + (iy + .5) * resolution - y) <= radius)
        return blocked, (xmin, ymin, xmax, ymax)

    def resolve_nav_goal(self, object_id: str, robot_xy: list[float], *, observed_map=None) -> dict[str, Any]:
        """Transform the retrieved 3D object centre to its nearest reachable floor pose."""
        obj = self.objects.get(object_id)
        if obj is None:
            raise KeyError('场景图中不存在该物体。')
        if len(robot_xy) < 2 or not all(math.isfinite(float(v)) for v in robot_xy[:2]):
            raise ValueError('机器人当前定位无效，不能计算可达目标。')
        center_map = _transform(obj['position'], self.matrix)
        resolution, margin = .1, .28
        if observed_map is not None:
            from active_explorer import PLYPerceptualExplorer
            _, safe, resolution, xmin, ymin = PLYPerceptualExplorer._navigation_grid(observed_map)
            height, width = safe.shape
            blocked = {(int(col), int(row)) for row, col in zip(*np.where(~safe))}
        else:
            blocked, bounds = self._blocked_cells(resolution, margin)
            xmin, ymin, xmax, ymax = bounds
            width, height = round((xmax - xmin) / resolution), round((ymax - ymin) / resolution)

        def cell(point):
            return (math.floor((point[0] - xmin) / resolution),
                    math.floor((point[1] - ymin) / resolution))

        def xy(index):
            return xmin + (index[0] + .5) * resolution, ymin + (index[1] + .5) * resolution

        def legal(index):
            x, y = index
            return 0 <= x < width and 0 <= y < height and index not in blocked

        sx, sy = cell(robot_xy)
        start = None
        for radius in range(0, 9):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    candidate = (sx + dx, sy + dy)
                    if legal(candidate):
                        start = candidate
                        break
                if start:
                    break
            if start:
                break
        if start is None:
            raise ValueError('当前位置不在可通行地图中。')

        # Flood-fill the actual free-space grid so a geometrically close pose behind
        # a wall or counter is never returned to Nav2.
        reachable = {start}
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                nxt = (x + dx, y + dy)
                if nxt in reachable or not legal(nxt):
                    continue
                if dx and dy and (not legal((x + dx, y)) or not legal((x, y + dy))):
                    continue
                reachable.add(nxt)
                queue.append(nxt)

        cx, cy = center_map[:2]
        newest = (obj.get('evidence') or {}).get('observations', [])
        original = (newest[-1].get('robot_pose_map') if newest else None) or robot_xy
        reference_angle = math.atan2(original[1]-cy, original[0]-cx)
        object_goals = bool(self.scene.get('gaussians')) and not self.waypoints
        low, preferred, high = (.95, 1.8, 2.2) if object_goals else (.35, .35, 1.25)
        candidates = []
        staging = []
        current_distance = math.hypot(cx-robot_xy[0], cy-robot_xy[1])
        for ix, iy in reachable:
            gx, gy = xy((ix, iy))
            distance = math.hypot(gx - cx, gy - cy)
            travel = math.hypot(gx - robot_xy[0], gy - robot_xy[1])
            direction = math.atan2(gy-cy, gx-cx)
            viewpoint_penalty = .45*(1-math.cos(direction-reference_angle)) if object_goals else 0
            if low <= distance <= high:
                candidates.append((abs(distance-preferred)+.08*travel+viewpoint_penalty, distance, gx, gy))
            elif observed_map is not None and distance > high and distance < current_distance-.5:
                staging.append((distance+.08*travel, distance, gx, gy))
        if not (candidates or staging):
            raise ValueError(f"{obj['name']} 附近没有从当前位置可达的 Nav2 目标点。")
        _, distance, gx, gy = min(candidates or staging)
        yaw = math.atan2(cy - gy, cx - gx)
        return {
            'object_id': object_id,
            'object_name': obj['name'],
            'room_name': self.rooms[obj['room_id']]['name'],
            'object_center_scene': list(map(float, obj['position'])),
            'object_center_map': center_map,
            'navigation_goal_map': [gx, gy, yaw],
            'approach_distance': distance, 'staging': not bool(candidates),
            'frame_id': 'map',
            'transform': self.scene['coordinate_transform'],
        }

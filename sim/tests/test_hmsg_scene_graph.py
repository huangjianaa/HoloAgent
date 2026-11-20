"""Persistent HMSG instance-association tests."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmsg_scene_graph import HMSGSceneGraph


def scene_fixture():
    return {
        'id': 'association-test', 'name': 'Association Test', 'objects': [], 'rooms': [],
        'bounds': [-5.0, -5.0, 5.0, 5.0],
        'waypoints': {
            'one_point_1': {'name': '区域 1', 'position': [1.0, 0.0, 0.0], 'aliases': ['区域1']},
            'one_point_2': {'name': '区域 2', 'position': [2.0, 0.0, 0.0], 'aliases': ['区域2']},
        }, 'semantic_objects': [],
        'coordinate_transform': {
            'from': 'test', 'to': 'map',
            'matrix': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        },
    }


class ObjectAssociationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.graph = HMSGSceneGraph(
            scene_fixture(), memory_path=Path(self.temp.name) / 'hmsg.json')

    def add_plant(self, object_id='plant', position=None, embedding=None):
        evidence = {'query': '盆栽'}
        if embedding is not None:
            evidence.update(clip_embedding=embedding,
                            embedding_model_id=self.graph.embedding_model_id)
        return self.graph.add_detected_object(
            object_id=object_id, name='盆栽', category='盆栽',
            position=position or [0.0, 0.0, .4], aliases=[], confidence=.9,
            evidence=evidence)

    def test_spatial_association_does_not_require_clip(self):
        original = self.add_plant()
        association = self.graph.find_object_association(
            category='盆栽', position=[.2, 0.0, .4])
        self.assertEqual(association['object']['id'], original['object_id'])
        self.assertEqual(association['method'], 'category_and_spatial')

    def test_clip_appearance_can_link_nearby_cross_view_observation(self):
        original = self.add_plant(embedding=[1.0, 0.0])
        association = self.graph.find_object_association(
            category='盆栽', position=[.8, 0.0, .4], clip_embedding=[.99, .01])
        self.assertEqual(association['object']['id'], original['object_id'])
        self.assertEqual(association['method'], 'category_spatial_and_clip_appearance')
        self.assertGreater(association['score'], .99)

    def test_dissimilar_or_ambiguous_appearance_creates_no_association(self):
        self.add_plant(embedding=[1.0, 0.0])
        self.assertIsNone(self.graph.find_object_association(
            category='盆栽', position=[.8, 0.0, .4], clip_embedding=[-1.0, 0.0]))
        self.add_plant(object_id='second', position=[1.4, 0.0, .4], embedding=[1.0, 0.0])
        self.assertIsNone(self.graph.find_object_association(
            category='盆栽', position=[.8, 0.0, .4], clip_embedding=[1.0, 0.0]))

    def test_user_region_correction_persists_without_visual_confirmation(self):
        self.add_plant()
        corrected = self.graph.record_user_correction(
            object_id='plant', waypoint_id='one_point_1', note='目标在区域 1 附近')
        self.assertIsNone(corrected['verification'])
        correction = corrected['user_corrections'][-1]
        self.assertFalse(correction['visual_confirmation'])
        self.assertEqual(correction['waypoint_id'], 'one_point_1')
        self.graph.record_user_correction(
            object_id='plant', waypoint_id='one_point_2', note='改到区域 2')
        edges = [edge for edge in self.graph.edges if edge['relation'] == 'user_region_hint']
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]['target'], 'waypoint__one_point_2')

        restored = HMSGSceneGraph(
            scene_fixture(), memory_path=Path(self.temp.name) / 'hmsg.json')
        obj = restored.get_object('plant')
        self.assertEqual(len(obj['user_corrections']), 2)
        self.assertEqual(obj['user_corrections'][-1]['note'], '改到区域 2')
        self.assertIsNone(obj['verification'])
        self.assertIn('waypoint__one_point_2', [edge['target'] for edge in obj['relations']
                                      if edge['relation'] == 'user_region_hint'])

    def test_official_hmsg_import_preserves_map_coordinates_and_source(self):
        root = Path(self.temp.name) / 'official'
        (root / 'objects').mkdir(parents=True)
        (root / 'objects' / '0_0_5.json').write_text(json.dumps({
            'object_id': '0_0_5', 'room_id': '0_0', 'name': 'plants',
        }))
        vertices = np.asarray([(7.0, 1.0, -2.0), (7.0, 1.0, -2.0)],
                              dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
        header = (b'ply\nformat binary_little_endian 1.0\nelement vertex 2\n'
                  b'property float x\nproperty float y\nproperty float z\nend_header\n')
        (root / 'objects' / '0_0_5.ply').write_bytes(header + vertices.tobytes())
        imported = self.graph.load_official_hmsg(root)
        self.assertEqual(imported['object_count'], 1)
        obj = self.graph.get_object('fsr_0_0_5')
        self.assertEqual(obj['source'], 'official_ovo_hmsg')
        np.testing.assert_allclose(obj['center_map'], [7.0, 2.0, 1.0])
        self.assertTrue(obj['evidence']['requires_fresh_visual_verification'])
        matches = self.graph.search('找 plants')['matches']
        self.assertEqual([match['object_id'] for match in matches], ['fsr_0_0_5'])

    def test_category_is_still_required(self):
        self.add_plant(embedding=[1.0, 0.0])
        self.assertIsNone(self.graph.find_object_association(
            category='椅子', position=[.8, 0.0, .4], clip_embedding=[1.0, 0.0]))


if __name__ == '__main__':
    unittest.main()

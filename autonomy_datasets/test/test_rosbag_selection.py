# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for selecting the rosbags to replay by the IDs of their scenes (parameter 'replay_scenes').

A benchmark replays the scenes it selects only, also from rosbags streamed from S3, where the
rosbags that are not selected are never transferred. Scenes are selected by their ID, as the
scene index in a rosbag's name depends on the order the rosbags were generated in.
"""

import unittest

from autonomy_datasets.datasets.rosbag.rosbag import (
    parse_scene_ids,
    rosbag_name,
    scene_id_from_rosbag_name,
    select_rosbags,
)

DATASET = "nuscenes"
SPLIT = "mini"
# scenes 'scene-0061', 'scene-0103' and 'scene-0553' of nuScenes, identified by their tokens
SCENE_IDS = ["cc8c0bf57f984915a77078b10eb33198", "fcbccedd61424f1b85dcbf8f897f9754", "6f83169d067343658251f72e1dd17dbc"]
LOCAL_BAGS = [
    f"/datasets/nuscenes/bags/1.5.0/nuscenes_mini_{index:05d}_{scene_id}" for index, scene_id in enumerate(SCENE_IDS, 1)
]
S3_BAGS = [bag.replace("/datasets", "s3://rosbags/datasets") for bag in LOCAL_BAGS]


class TestRosbagSelection(unittest.TestCase):
    """The rosbags of the selected scenes are replayed, in the order they are stored."""

    def test_rosbags_are_named_by_their_directory(self):
        """Local paths and S3 URIs, with or without a trailing slash, are named alike."""
        self.assertEqual(rosbag_name(LOCAL_BAGS[0]), f"nuscenes_mini_00001_{SCENE_IDS[0]}")
        self.assertEqual(rosbag_name(S3_BAGS[0] + "/"), f"nuscenes_mini_00001_{SCENE_IDS[0]}")

    def test_scene_id_is_the_name_after_the_scene_index(self):
        """The scene ID may contain underscores; a rosbag not named after a scene of the split has none."""
        self.assertEqual(scene_id_from_rosbag_name(S3_BAGS[0] + "/", DATASET, SPLIT), SCENE_IDS[0])
        tum_traffic_bag = "/bags/tum_traffic_r02_00003_r02_s01_00002"
        self.assertEqual(scene_id_from_rosbag_name(tum_traffic_bag, "tum_traffic", "r02"), "r02_s01_00002")
        # a rosbag of split 'mini_val', whose name also starts with the prefix of split 'mini'
        self.assertIsNone(scene_id_from_rosbag_name("/bags/nuscenes_mini_val_00001_token", DATASET, SPLIT))
        self.assertIsNone(scene_id_from_rosbag_name("/bags/nuscenes_mini_00001", DATASET, SPLIT))
        self.assertIsNone(scene_id_from_rosbag_name("/bags/unrelated_name", DATASET, SPLIT))

    def test_scene_ids_are_parsed_from_a_comma_separated_list(self):
        """Blanks and repetitions are dropped; an empty value names no scene."""
        self.assertEqual(parse_scene_ids(" a, b,,a ,"), ["a", "b"])
        self.assertEqual(parse_scene_ids(""), [])

    def test_the_selected_scenes_are_replayed_in_their_stored_order(self):
        """Local and S3 rosbags are selected alike, whatever order the scenes are named in."""
        for bags in (LOCAL_BAGS, S3_BAGS):
            selected, missing = select_rosbags(bags, [SCENE_IDS[2], SCENE_IDS[0]], DATASET, SPLIT)
            self.assertEqual(selected, [bags[0], bags[2]])
            self.assertEqual(missing, [])

    def test_a_scene_is_selected_whatever_its_index(self):
        """The same scene is selected in a storage whose rosbags were generated in another order."""
        regenerated = [
            f"/other/nuscenes/bags/1.5.0/nuscenes_mini_{index:05d}_{scene_id}"
            for index, scene_id in enumerate(reversed(SCENE_IDS), 1)
        ]
        selected, missing = select_rosbags(regenerated, [SCENE_IDS[0]], DATASET, SPLIT)
        self.assertEqual(selected, ["/other/nuscenes/bags/1.5.0/nuscenes_mini_00003_cc8c0bf57f984915a77078b10eb33198"])
        self.assertEqual(missing, [])

    def test_scene_ids_of_no_stored_rosbag_are_reported(self):
        """A scene ID matches a whole scene ID only, neither a rosbag name nor a part of a scene ID."""
        names = [SCENE_IDS[1], rosbag_name(LOCAL_BAGS[0]), SCENE_IDS[2][:8], "scene-0553"]
        selected, missing = select_rosbags(LOCAL_BAGS, names, DATASET, SPLIT)
        self.assertEqual(selected, [LOCAL_BAGS[1]])
        self.assertEqual(missing, names[1:])

    def test_without_scene_ids_every_rosbag_is_selected(self):
        """An empty selection replays the whole split, as without the parameter."""
        self.assertEqual(select_rosbags(LOCAL_BAGS, [], DATASET, SPLIT), (LOCAL_BAGS, []))


if __name__ == "__main__":
    unittest.main()

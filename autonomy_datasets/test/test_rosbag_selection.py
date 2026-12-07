# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for selecting the rosbags to replay by their names (parameter 'replay_rosbags').

A benchmark replays the scenes it selects only, also from rosbags streamed from S3, where the
rosbags that are not selected are never transferred.
"""

import unittest

from autonomy_datasets.datasets.rosbag.rosbag import parse_rosbag_names, rosbag_name, select_rosbags

LOCAL_BAGS = [
    "/datasets/nuscenes/bags/1.5.0/nuscenes_v1.0-mini_00001_scene-0061",
    "/datasets/nuscenes/bags/1.5.0/nuscenes_v1.0-mini_00002_scene-0103",
    "/datasets/nuscenes/bags/1.5.0/nuscenes_v1.0-mini_00003_scene-0553",
]
S3_BAGS = [bag.replace("/datasets", "s3://rosbags/datasets") for bag in LOCAL_BAGS]


class TestRosbagSelection(unittest.TestCase):
    """The named rosbags are replayed, in the order they are stored."""

    def test_rosbags_are_named_by_their_directory(self):
        """Local paths and S3 URIs, with or without a trailing slash, are named alike."""
        self.assertEqual(rosbag_name(LOCAL_BAGS[0]), "nuscenes_v1.0-mini_00001_scene-0061")
        self.assertEqual(rosbag_name(S3_BAGS[0] + "/"), "nuscenes_v1.0-mini_00001_scene-0061")

    def test_names_are_parsed_from_a_comma_separated_list(self):
        """Blanks and repetitions are dropped; an empty value names no rosbag."""
        self.assertEqual(parse_rosbag_names(" a, b,,a ,"), ["a", "b"])
        self.assertEqual(parse_rosbag_names(""), [])

    def test_the_named_rosbags_are_selected_in_their_stored_order(self):
        """Local and S3 rosbags are selected alike, whatever order they are named in."""
        names = ["nuscenes_v1.0-mini_00003_scene-0553", "nuscenes_v1.0-mini_00001_scene-0061"]
        for bags in (LOCAL_BAGS, S3_BAGS):
            selected, missing = select_rosbags(bags, names)
            self.assertEqual(selected, [bags[0], bags[2]])
            self.assertEqual(missing, [])

    def test_names_of_no_stored_rosbag_are_reported(self):
        """A name matches a whole directory name only, not a part of it."""
        selected, missing = select_rosbags(LOCAL_BAGS, ["nuscenes_v1.0-mini_00002_scene-0103", "scene-0061"])
        self.assertEqual(selected, [LOCAL_BAGS[1]])
        self.assertEqual(missing, ["scene-0061"])

    def test_without_names_every_rosbag_is_selected(self):
        """An empty selection replays the whole split, as without the parameter."""
        self.assertEqual(select_rosbags(LOCAL_BAGS, []), (LOCAL_BAGS, []))


if __name__ == "__main__":
    unittest.main()

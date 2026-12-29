# `autonomy_datasets`

Integrates automated driving datasets into the ROS 2 ecosystem

## Nodes

### `autonomy_datasets`

Samples are published as fast as the playback advances until the first request is received on the
`request_samples` service. From then on, playback is controlled by the requesting node, e.g. by a
benchmark that evaluates every sample it receives: samples are only published while a request is
being processed, and a request is answered once its samples have been published. Start the node
with `start_paused:=true` to publish no sample before the first request.

Samples are identified by their position within the playback pass, starting at 0. Since playback
cannot rewind, requested samples that have already been passed are reported as not published.

```bash
# publish the next sample and wait until it has been published
ros2 service call /datasets/request_samples autonomy_datasets_msgs/srv/RequestSamples "{mode: 1, num_samples: 1}"

# publish selected samples, skipping all samples in between
ros2 service call /datasets/request_samples autonomy_datasets_msgs/srv/RequestSamples "{mode: 2, sample_ids: [10, 12, 15]}"

# publish all remaining samples and wait for the end of the dataset
ros2 service call /datasets/request_samples autonomy_datasets_msgs/srv/RequestSamples "{mode: 0}"
```

##### Selecting Topics

The topics of all datasets follow the same naming scheme, e.g. `camera_01/image_raw`,
`lidar_01/point_cloud` or `object_list/lidar_01`. The published topics are selected by patterns of
their names: a topic is published if it matches any pattern of `include_topics` and no pattern of
`exclude_topics`. Patterns are shell-style wildcards matched against the complete topic name, where
`*` also matches `/`, and a pattern also matches the topics below the namespace it names, e.g.
`object_list/lidar_01` also matches `object_list/lidar_01/meta_info`. The data of topics that are
not published is not loaded, and the same selection applies when replaying rosbags, also with
`replay_only:=true`. Datasets generated from custom rosbags publish the recorded topics under their
recorded names, unless they are remapped with `custom_rosbags_topic_remappings`, and are selected by
these names, e.g. `exclude_topics: ["drivers/*/image"]`, which also excludes the compressed images
below them, e.g. `/drivers/front_camera/image/compressed`. Images and point clouds recorded
compressed are published as recorded and decompressed, see below.

```yaml
/**/*:
  ros__parameters:
    include_topics: ["*"]
    exclude_topics: ["camera_*", "radar_*", "lidar_0[2-9]", "lidar_1*", "object_list/*/meta_info"]
```

ROS ignores empty lists in parameter files, so a parameter file that excludes no topic while
overriding another one sets `exclude_topics: [""]`.

##### Compressed Images and Point Clouds

Camera images and point clouds can be stored compressed in the rosbags, e.g. as JPEG or by Cloudini,
which takes a fraction of the size of raw ones; the datasets generated from custom rosbags store the
images and point clouds recorded compressed as recorded. Such a topic is published as stored and
also decompressed on the topic named without the transport, unless that topic is published itself:
a topic of `sensor_msgs/msg/CompressedImage` named after the `compressed` transport of
image_transport, e.g. `/camera/image/compressed`, as `sensor_msgs/msg/Image` on `/camera/image`, and
a topic of `point_cloud_interfaces/msg/CompressedPointCloud2` named after a transport of
point_cloud_transport, e.g. `/lidar/points/cloudini`, as `sensor_msgs/msg/PointCloud2` on
`/lidar/points`. Messages are only decompressed while their topic has subscribers, as decompressing
takes a few milliseconds, e.g. about 2 ms for a JPEG image of 1280x720 pixels and about 5 ms for a
Cloudini point cloud of 131,072 points. With `wait_for_ack:=true`, a subscriber of either topic
counts as a subscriber of the messages.

##### Building Samples

Rosbags store the messages of a dataset at the rates the dataset provides them at. Which of them form a sample is decided when they are published, so that the same rosbags are replayed as different samples without generating them again, for all datasets alike. The pass generating the rosbags publishes the same samples as the ones replaying them.

`sample_trigger` selects when a sample is taken:

- `dataset`: for each sample the dataset provides, e.g. each annotated keyframe. This is the default, except for custom rosbags, which provide no samples. Messages a dataset provides between two samples, e.g. ego data of a higher rate, are part of the later one.
- `period`: at every multiple of `sample_period_seconds`. A sample is stamped with the end of its period. This is the default of custom rosbags.
- `reference_topic`: for each message of `sample_reference_topic`, e.g. each scan of a lidar.

A sample holds no message that is newer than its stamp on `/clock`. `sample_topic_policies` selects which of the older ones it holds, as a YAML mapping of the published topics to their policies, and of `default` to the policy of all others:

- `mode: all`: all messages since the previous sample. This is the default.
- `mode: latest`: the latest message, also if it was already part of the previous sample.
- `mode: last_n`: the latest `n` messages, also if they were already part of the previous sample.
- `max_age`: leaves out messages that are older than this number of seconds at the stamp of the sample.

```yaml
/**/*:
  ros__parameters:
    # a sample per scan of the top lidar, with the latest ego data and the last five IMU messages
    sample_trigger: reference_topic
    sample_reference_topic: lidar_01/point_cloud
    sample_topic_policies: |
      default: {mode: all}
      ego_data: {mode: latest, max_age: 0.1}
      /imu/data: {mode: last_n, n: 5, max_age: 0.5}
```

- With a topic of the mode `latest` or `last_n`, the trigger `period` also takes a sample in periods without any message, so that missing data is noticed, even if all messages have exceeded their `max_age`. No samples are taken in gaps longer than `sample_max_gap_seconds`, e.g. while a recording was paused, or if a recorded clock jumps. With the mode `all` only, periods without a message are skipped.
- The transforms of `/tf` are spread over the messages of several broadcasters, so that `default` is not applied to it: a sample holds all its messages, unless it has a policy of its own. Every sample holds the latest message of `/tf_static`, which accepts no policy.
- The message of a topic recorded from a latched publisher, e.g. a map, is part of the first sample after it was received, however old it is, and thereby of the first sample of every scene.
- Each scene is sampled on its own, so that replaying selected scenes publishes the same samples of them as replaying all: no messages are retained from the previous scene.
- Messages are sampled by the times they are stored at, i.e. the times of the samples of a dataset, or the receive times of a custom rosbag. Sampling them by their header stamps is not implemented (see [issue](https://github.com/thinking-cars/autonomy_datasets/issues/57)).

##### Sample Info

As the messages of a sample may keep differing header stamps, the node publishes an `autonomy_datasets_msgs/msg/SampleInfo` after the messages of each sample: its ID, scene ID and stamp, and the topic and header of each of its messages, including the ones published decompressed, by which subscribers assign the messages they receive to the sample. It is published on `~/sample_info`, i.e. on `/datasets/sample_info` by default.

##### Several Messages per Sample

A sample may hold several messages of a topic, e.g. of an IMU recorded in a custom rosbag, which are
published in the order they were received. A publisher queues up to 10 messages until its
subscribers have received them; before publishing more messages of a sample, the node waits for the
queued ones to be received, for at most a second each time, so that no message is dropped.
Subscribers should use a queue depth holding the messages of a sample.

##### Streaming Rosbags from S3

Existing rosbags can be replayed from an S3 bucket, e.g. on a MinIO server, without downloading them
first. They are stored there with the same layout as below `datasets_path`, i.e. in
`<rosbag_s3_url>/<dataset>/bags/<version>/<rosbag>/`. Only the parts of a rosbag that hold messages
of the published topics are downloaded, so that e.g. camera images are not transferred with
`exclude_topics: ["camera_*"]`. Rosbags in S3 are only replayed, so `rosbag_s3_url` implies
`replay_only:=true`: the raw data of the dataset is not required, and the topics stored in the
rosbags that are selected by `include_topics` and `exclude_topics` are published.

```bash
export AWS_ACCESS_KEY_ID=<access key> AWS_SECRET_ACCESS_KEY=<secret key>
ros2 launch autonomy_datasets autonomy_datasets.launch.py dataset:=nuscenes \
  rosbag_s3_url:=s3://<bucket>/<prefix> s3_endpoint_url:=https://<minio server>:9000
```

With `replay_scenes`, only the rosbags of the listed scenes of the split are replayed, e.g. the scenes
a benchmark selects, so that the others are not transferred either. A scene is listed by its ID, as
`published_scene_ids` returns it, e.g. the scene token for nuScenes. A rosbag is selected by the
scene ID it is named after, i.e. its name `<dataset>_<split>_<index>_<scene ID>` after the index,
as the index only reflects the order the rosbags were generated in. The selected scenes are replayed
completely or not at all: the node fails if a selected scene has no rosbag, or its rosbag is corrupted
or lacks its scene ID, and a sample request is answered as failed if the data of a selected scene
turns out corrupted while it is replayed, so that a benchmark never runs on a subset of its scenes.

```bash
ros2 launch autonomy_datasets autonomy_datasets.launch.py dataset:=nuscenes dataset_split:=mini_val \
  rosbag_s3_url:=s3://<bucket>/<prefix> s3_endpoint_url:=https://<minio server>:9000 \
  replay_scenes:=fcbccedd61424f1b85dcbf8f897f9754,325cef682f064c55a255f2625c533b75
```

A request to the S3 server that fails transiently, e.g. as the connection is refused, breaks off, or
does not respond within 20 s, is retried up to 3 times, after 2, 4 and 8 s, and each retry is logged
as a warning. A request that fails on all attempts stops the replay, about a minute and a half after
the connection broke off at most, and answers a pending sample request as failed, rather than
skipping the rosbags that cannot be streamed as if they were corrupted.

The TLS certificate of the S3 server is verified. For a server whose certificate does not verify,
e.g. a self-signed one, either trust its certificate authority with the environment variable
`AWS_CA_BUNDLE`, or turn the verification off with `s3_verify_tls:=false`, which exposes the
connection, including the credentials, to whoever can intercept it.

A rosbag can only be downloaded selectively if each of its messages is stored in an MCAP chunk of
its own, which is how rosbags are written (see `chunkSize` in
[`mcap_storage_config.yaml`](config/mcap_storage_config.yaml)). Rosbags written with larger chunks
are still streamed, but download most of their sensor data along with the other topics; regenerate
them with `overwrite_rosbag:=true` before uploading them. The map of a scene is stored as a file in
the directory of each rosbag, so that a rosbag directory can be uploaded as it is.

```mermaid
flowchart LR
    NODE("autonomy_datasets")
    SS0:::hidden o--o|~/request_samples| NODE
    NODE -->|~/sample_info| P0:::hidden
    classDef hidden display: none;
```

#### Published Topics

| Topic | Type | Description |
| --- | --- | --- |
| `~/sample_info` | `autonomy_datasets_msgs/msg/SampleInfo` | ID, scene ID and stamp of each published sample and the topic and header of each of its messages, published after them |

#### Service Servers

| Service | Type | Description |
| --- | --- | --- |
| `~/request_samples` | `autonomy_datasets_msgs/srv/RequestSamples` | publish samples of the dataset on request, answered once the requested samples have been published |

#### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `datasets_path` | `string` | `/datasets` | path to datasets directory |
| `dataset` | `string` | `waymo_open_dataset` | name of the dataset to use |
| `include_topics` | `string[]` | `[*]` | patterns of the topics of the dataset to publish, e.g. 'camera_*' or 'object_list/lidar_01'; '*' matches any characters, including '/', and a pattern also matches the topics below the namespace it names; '/clock' is always published |
| `exclude_topics` | `string[]` | `[]` | patterns of the topics of the dataset not to publish, even if they match 'include_topics', e.g. 'radar_*' or 'object_list/*/meta_info' |
| `rosbag_s3_url` | `string` | - | S3 URI of a datasets directory to stream existing rosbags from instead of reading them from 'datasets_path', e.g. 's3://bucket/datasets'; credentials are read from the environment variables 'AWS_ACCESS_KEY_ID' and 'AWS_SECRET_ACCESS_KEY'; implies 'replay_only:=true' |
| `s3_endpoint_url` | `string` | - | URL of the S3 server to stream rosbags from, e.g. 'https://minio.example.com:9000'; taken from the environment variable 'AWS_ENDPOINT_URL' if empty |
| `s3_verify_tls` | `bool` | `true` | whether to verify the TLS certificate of the S3 server to stream rosbags from; disable only for a server whose certificate does not verify, e.g. a self-signed one |
| `dataset_split` | `string` | `validation_mini` | split of the dataset to use |
| `start_paused` | `bool` | `false` | whether to start playback paused, publishing samples only when they are requested via the 'request_samples' service |
| `target_frame_rate` | `float` | `0.0` | playback speed multiplier based on recorded timestamps (1.0 = real-time, 2.0 = double speed, 0.0 = unlimited) |
| `publish_samples` | `bool` | `true` | whether to publish samples to ROS topics |
| `write_rosbag` | `bool` | `true` | whether to write samples to rosbag |
| `overwrite_rosbag` | `bool` | `false` | whether to overwrite existing rosbags instead of replaying them |
| `continue` | `bool` | `false` | whether to continue writing rosbags of the scenes not stored yet, skipping the stored ones |
| `replay_only` | `bool` | `false` | whether to only replay existing rosbags, which does not require the raw data of the dataset |
| `wait_for_ack` | `bool` | `true` | whether to wait for subscriber acknowledgement after publishing |
| `loop` | `bool` | `false` | restart from the beginning after publishing all samples |
| `sample_trigger` | `string` | - | what triggers a sample: 'dataset' for the samples the dataset provides, 'period' for samples at a fixed period, or 'reference_topic' for a sample per message of a topic; if empty, 'dataset', or 'period' for 'custom_rosbags', which provides no samples |
| `map_frame_id` | `string` | `map` | TF frame the Lanelet2 map is anchored to |
| `map_contents` | `string` | `BLANK_MAP_CONTENTS` | Lanelet2 map (OSM XML) of the current scene |
| `origin_lat` | `float` | `0.0` | WGS84 latitude of the current scene's map origin |
| `origin_lon` | `float` | `0.0` | WGS84 longitude of the current scene's map origin |
| `replay_scenes` | `string` | - | comma-separated IDs of the scenes of the split to replay from existing rosbags, as 'published_scene_ids' returns them, e.g. nuScenes scene tokens; a rosbag is selected by the scene ID it is named after, i.e. its name after '<dataset>_<split>_<index>_'; all rosbags of the split if empty; implies 'replay_only:=true' |
| `waymo_lidar_object_list_filter_cam_front` | `bool` | `false` | use only objects covered by front camera |
| `waymo_min_lidar_points_in_bbox` | `int` | `1` | minimum number of lidar points required in a bounding box |
| `sample_period_seconds` | `float` | `0.1` | period in seconds of the samples of the trigger 'period', each of which is timestamped at the end of its period |
| `sample_reference_topic` | `string` | - | published topic each message of which triggers a sample with the trigger 'reference_topic', e.g. 'lidar_01/point_cloud' |
| `sample_topic_policies` | `string` | - | YAML mapping of published topics, and of 'default' for all others, to the policy selecting the messages of a sample: 'mode' ('all' since the previous sample, 'latest' or 'last_n'), 'n' of 'last_n' and optional 'max_age' in seconds; all messages since the previous sample if empty |
| `sample_max_gap_seconds` | `float` | `10.0` | longest time in seconds without any message in which the trigger 'period' takes samples of the messages retained by 'latest' or 'last_n'; no samples are taken in longer gaps, e.g. of a paused recording |
| `sample_time_basis` | `string` | `received` | time basis of the samples and message ages; only 'received', the times the messages are stored at, is implemented, as header time requires reordering |
| `publish_lanelet2_map` | `bool` | `true` | whether to publish each scene's map as a Lanelet2 map via the 'map_contents' parameter |
| `nuscenes_lanelet2_lane_width` | `float` | `3.0` | assumed lane width in meters used to synthesize lane boundaries during Lanelet2 conversion |
| `truckscenes_auto_download` | `bool` | `true` | whether to download and extract TruckScenes when it is not available locally |
| `truckscenes_download_workers` | `int` | `8` | number of TruckScenes release archives to download concurrently |
| `nvidia_filter_countries` | `string` | - | comma-separated list of countries to include (e.g. 'Germany,France'); if empty, includes all countries |
| `driving_auto_download` | `bool` | `true` | whether to download and extract DrivIng when it is not available locally |
| `driving_download_workers` | `int` | `8` | number of DrivIng archive chunks to download concurrently |
| `driving_rosbag_duration_seconds` | `float` | `20.0` | duration of each DrivIng rosbag scene in seconds |
| `tum_traffic_extract_archives` | `bool` | `true` | whether to extract manually downloaded TUM Traffic archives found in the dataset directory |
| `tum_traffic_sync_tolerance_seconds` | `float` | `0.1` | maximum time difference for matching a TUM Traffic sensor to a frame in seconds |
| `tum_traffic_rosbag_duration_seconds` | `float` | `20.0` | duration of each TUM Traffic rosbag scene in seconds |
| `tum_traffic_labels_in_base_frame` | `bool` | `false` | whether TUM Traffic 3D labels are annotated in the station base frame instead of the frame of the sensor they are stored for |
| `zod_anonymization` | `string` | `blur` | anonymization of the published Zenseact Open Dataset camera images (blur, dnat) |
| `zod_image_scale` | `float` | `1.0` | factor the native 3848x2168 Zenseact Open Dataset camera images are scaled by |
| `zod_sync_tolerance_seconds` | `float` | `0.1` | maximum time difference for matching a Zenseact Open Dataset sensor to a frame in seconds |
| `zod_rosbag_duration_seconds` | `float` | `20.0` | duration of each rosbag scene of a Zenseact Open Dataset sequence or drive in seconds |
| `zod_motion_compensate_lidar` | `bool` | `true` | whether to motion-compensate Zenseact Open Dataset point clouds onto the timestamp of the sample they are published in |
| `zod_auto_download` | `bool` | `true` | whether to download the Zenseact Open Dataset when it is not available locally |
| `zod_download_url` | `string` | - | personal Zenseact Open Dataset download link; read from the ZOD_DOWNLOAD_URL environment variable if empty |
| `fzi_aura_scenes` | `string` | - | comma-separated FZI-AURA scene IDs to publish; all scenes of the selected split if empty |
| `fzi_aura_samples` | `string` | `keyframes` | FZI-AURA sample stream to publish (keyframes, all) |
| `fzi_aura_lidar_stage` | `string` | `motion_compensated` | processing stage of the published FZI-AURA lidar point clouds (motion_compensated, raw) |
| `fzi_aura_publish_semantic_labels` | `bool` | `true` | whether to publish the semantic FZI-AURA lidar labels as point fields |
| `fzi_aura_image_scale` | `float` | `1.0` | factor the native FZI-AURA camera images are scaled by |
| `fzi_aura_auto_download` | `bool` | `true` | whether to download FZI-AURA when it is not available locally |
| `fzi_aura_download_layers` | `string` | - | comma-separated FZI-AURA data layers to download; the default selection of the FZI-AURA SDK downloader if empty |
| `publish_lanelet2_map` | `bool` | `true` | whether to publish each scene's map as a Lanelet2 map via the 'map_contents' parameter |
| `fzi_aura_lanelet2_lane_width` | `float` | `3.5` | assumed lane width in meters used to synthesize the lane boundaries of OpenStreetMap roads |
| `fzi_aura_overpass_url` | `string` | `https://overpass-api.de/api/interpreter` | Overpass API endpoint the OpenStreetMap roads of the FZI-AURA Lanelet2 maps are fetched from |
| `custom_rosbags_rosbag_duration_seconds` | `float` | `20.0` | duration of each rosbag scene a custom rosbag is split into in seconds; 0.0 converts each custom rosbag into a single scene |
| `custom_rosbags_use_recorded_clock` | `bool` | `true` | whether to time the messages of a custom rosbag recording the '/clock' topic, e.g. in simulation, by the recorded clock instead of by their receive timestamps |
| `custom_rosbags_topic_remappings` | `string[]` | `[]` | remappings of recorded topics of the custom rosbags to the topics they are published on, e.g. '/localization/ego_data:=ego_data' |

## Launch Files

### [`autonomy_datasets.launch.py`](launch/autonomy_datasets.launch.py)

| Argument | Default | Description |
| --- | --- | --- |
| `request_samples` | `"~/request_samples"` | service to request samples to be published |
| `sample_info` | `default_sample_info_topic` | topic listing the messages of each published sample (next to 'request_samples' by default) |
| `dataset` | `"fzi_aura"` | dataset name |
| `config` | `""` | path to a parameter file (inferred from 'dataset' if empty) |
| `name` | `"datasets"` | node name |
| `namespace` | `""` | node namespace |
| `log_level` | `"info"` | ros logging level |
| `use_sim_time` | `"true"` | use sim time |
| `datasets_path` | `"/datasets"` | path where raw datasets are stored |
| `start_paused` | `"false"` | publish samples only when they are requested via the request_samples service |
| `target_frame_rate` | `"1.0"` | target frame rate |
| `publish_samples` | `"true"` | publish dataset samples as ros messages |
| `write_rosbag` | `"true"` | write dataset samples to rosbag |
| `continue` | `"false"` | continue writing rosbags of the scenes not stored yet without replaying existing rosbags |
| `overwrite_rosbag` | `"false"` | overwrite existing rosbag instead of replaying |
| `replay_only` | `"false"` | only replay existing rosbags, which does not require the raw data of the dataset |
| `replay_scenes` | `""` | comma-separated IDs of the scenes of the split to replay from existing rosbags; all if empty; implies replay_only:=true |
| `rosbag_s3_url` | `""` | S3 URI of a datasets directory to stream existing rosbags from, e.g. 's3://bucket/datasets'; implies replay_only:=true |
| `s3_endpoint_url` | `""` | URL of the S3 server to stream rosbags from (environment variable 'AWS_ENDPOINT_URL' if empty) |
| `s3_verify_tls` | `"true"` | verify the TLS certificate of the S3 server; 'false' only for one whose certificate does not verify, e.g. a self-signed one |
| `wait_for_ack` | `"false"` | wait for subscriber acknowledgement after publishing |
| `loop` | `"false"` | restart from the beginning after publishing all samples |
| `rviz` | `"yes"` | start rviz for visualization |
| `rviz_config` | `""` | path to an rviz configuration file (inferred from 'dataset' if empty) |
| `rviz_start_delay` | `"2.0"` | delay in seconds before starting rviz to let the dataset node expose its parameter services |

# Messages of a sample, published on "~/sample_info" after them, so that subscribers can assign the
# messages they receive to a sample by their topic and header, e.g. when the messages of a sample of
# recorded data keep their original, differing header stamps.

# Stamp of the sample, as published on /clock
std_msgs/Header header
# ID of the sample within the current playback pass, as used by the request_samples service
uint64 sample_id
# ID of the scene the sample belongs to
string scene_id
# Topic of each message of the sample, in the order they were published, including the topics of
# messages that are stored compressed and also published decompressed
string[] topics
# Header of each message, parallel to 'topics'; empty for messages without a header, e.g. on /tf
std_msgs/Header[] headers

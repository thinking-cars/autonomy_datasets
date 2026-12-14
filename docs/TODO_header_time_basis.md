# TODO: Header-based sampling of custom rosbags

`custom_rosbags_time_basis` currently accepts `received` only. Passing `header`
fails explicitly, rather than silently selecting by receive time.

A future `header` implementation must address:

- Reading remains in storage/receive order; header stamps can arrive late or run
  backwards. A larger header is not evidence that an earlier sample is complete.
- Choose an exact offline index/sort or a bounded lateness buffer. Specify how
  messages beyond the lateness bound are handled and reported.
- Bound memory for large image/point-cloud streams, and define end-of-file flushing.
- Define timestamp extraction for headerless messages, multi-stamp messages such
  as `/tf`, zero stamps, and mismatched wall/simulation clocks.
- Define clock-reset and recording boundaries. Do not mix state across unrelated bags.
- Use one documented time basis for sample triggers, `latest`, `last_n` and
  `max_age`, while retaining original message headers for evaluation `max_skew`.
- Test delayed/out-of-order messages, equal stamps, absent headers, resets,
  reference-topic triggers, cached conversion and replay.

This is a local implementation backlog item; no external issue has been opened.

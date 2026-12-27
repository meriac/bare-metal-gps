# Tests

```bash
python3 -m pytest tests/                        # everything
python3 -m pytest tests/test_correlator.py      # one file
./tests/test_correlator.py                      # the test files are executable, too
GNSS_ACQ_DEVICE=cpu python3 -m pytest tests/    # force the CPU path
```

pytest is part of `requirements.txt`. No RTL-SDR stick and no window are needed: the
tests make their own synthetic signal (one satellite, 2.048 MS/s), use a stand-in
`rtl_tcp` server, and check the code against the real 250 ms sample recording that
comes with gnss-acq. The GPU tests are skipped when PyTorch finds no GPU.

## Test files

| File | Covers | Needs |
|---|---|---|
| [`test_gps_ca_code.py`](test_gps_ca_code.py) | the C/A codes | – |
| [`test_correlator.py`](test_correlator.py) | acquisition on the CPU, the picture, the automatic PRN search, the config file, reading a recording | – |
| [`test_tracking.py`](test_tracking.py) | tracking channels on a synthetic satellite with data bits | – |
| [`test_navigation.py`](test_navigation.py) | navigation data bits: word parity, bit synchronisation, the subframe preamble | – |
| [`test_tracking_gpu.py`](test_tracking_gpu.py) | the tracking correlations on the GPU give the same tracking; fallback to the CPU | a GPU (else skipped, except the fallback) |
| [`test_correlator_gpu.py`](test_correlator_gpu.py) | the GPU path gives the same results as the CPU path; fallback to the CPU | a GPU (else skipped, except the fallback) |
| [`test_live_view.py`](test_live_view.py) | the live view without opening a window | – |
| [`test_iq_live.py`](test_iq_live.py) | live reception against a stand-in `rtl_tcp` server | – |
| [`test_cli.py`](test_cli.py) | the whole `gnss-acq` command, end to end | – |
| [`test_sample_recording.py`](test_sample_recording.py) | the real 250 ms sample recording that comes with gnss-acq: six satellites | – |
| [`test_license_headers.py`](test_license_headers.py) | license files and headers, and that this page lists every test | – |

## Every test

| File | Test | What it checks |
|---|---|---|
| `test_gps_ca_code.py` | `test_first_ten_chips_match_standard` | the first 10 chips of all 32 PRNs equal the IS-GPS-200 table |
| | `test_code_is_1023_chips_of_plus_minus_one` | length and values of a code |
| | `test_gold_code_correlation_values` | auto- and cross-correlation only take the Gold-code values |
| | `test_sampled_replica_has_one_code_period` | 1023 chips become exactly 2048 samples |
| `test_correlator.py` | `test_finds_doppler_and_code_phase` | a synthetic satellite is found at its Doppler and code phase |
| | `test_absent_prn_is_not_detected` | a PRN that is not in the signal stays below the threshold |
| | `test_acquire_matches_superframes_and_find_peak` | `acquire()` is `superframes()` plus `find_peak()` |
| | `test_superframe_beats_single_frame` | summing frames raises the detection metric |
| | `test_single_precision_throughout` | every stage stays complex64 / float32 |
| | `test_superframe_image_order_orientation_and_size` | stripe order, highest Doppler on top, shared colour scale, BMP format and size |
| | `test_recording_start_utc_from_the_file_name` | the UTC start time read from a recording's name (also with a sample counter after the time); none without a valid date and time |
| | `test_time_stamp_in_the_top_right_corner` | the time stamp's text (start + signal time, across midnight) is drawn in the empty top-right corner and nowhere else |
| | `test_superframe_image_normalize_per_prn` | one colour scale per stripe (linear and logarithmic) |
| | `test_max_hold_keeps_the_colour_scale_for_one_second` | the colour scale is held for one second of signal, per scale, and forgotten after it |
| | `test_peak_markers_stay_outside_the_stripes` | red markers at the peak's Doppler and code offset, never inside a stripe |
| | `test_iq_sprites_match_histogram2d` | all IQ windows counted in one go equal each PRN's own 2-D histogram, also with few or no prompts |
| | `test_waveform_window_above_stripe` | the data-bit sweep above each stripe: 20 % high, bits as blue points at the IQ window's scale, red cursor at the newest millisecond |
| | `test_sweep_draws_logic_one_upwards` | with the polarity known from the preamble, a logic 1 is drawn upwards (inverted where needed); unknown: drawn as it comes |
| | `test_sweep_origin_moves_the_subframe_start_to_the_left` | with the origin at the subframe start the green band begins at the left edge; points and cursor shift with it |
| | `test_sweep_highlights_the_preamble` | a verified subframe start gets a faint green backdrop over its 160 ms, also across the right edge; points, zero line and cursor stay on top |
| | `test_iq_window_left_of_snr_bar` | the IQ window sits between stripe and SNR bar; two clusters show on the I axis; empty windows show only the axes |
| | `test_snr_is_peak_over_mean_in_db` | the SNR value of a stripe |
| | `test_superframe_image_logarithmic_scale` | log10 colours from the weakest to the strongest value |
| | `test_search_all_prns_finds_only_the_present_satellite` | `prns = auto`: of 32 PRNs only the synthetic one passes 6 dB |
| | `test_config_prns_auto` | `prns` setting: `auto`, a list, and the old `[gps]` section is refused |
| | `test_config_normalize_per_prn` | shipped value and default of `normalize_per_prn` |
| | `test_config_max_hold` | shipped value and default of `max_hold_s`; negative refused |
| | `test_config_time_stamp` | shipped value and default of `time_stamp` |
| | `test_config_comments_stand_in_one_column` | comments of both config files start in one column, lines ≤ 100 |
| | `test_iq_file_every_nth_reads_only_the_needed_superframes` | time-lapse: only every N-th superframe is read |
| | `test_iq_file_two_channels_cs16` | a two-channel cs16 recording: either channel read, superframes `[channels, frames, n]`, from one-channel cs16 too |
| | `test_iq_file_cut_short` | a recording that ends inside an instant opens in every format, its whole instants count |
| | `test_config_channels_and_cs16` | `channels` 1 without the key, 2 with cs16, 3 refused; a live stick has one channel; an unknown format refused |
| | `test_two_channels_paint_green_magenta_and_white` | two channels in one stripe: channel 1 only green, channel 2 only magenta, both white, on one scale for the two; the 15 x 15 palette |
| | `test_one_receiver_keeps_the_colormap` | one receiver's data colours are the colormap's, cut to whole numbers |
| | `test_silent_receiver_leaves_the_other_ones_picture_alone` | logarithmic: a receiver with only zeros stays dark and does not stretch the other's scale, nor the max-hold |
| | `test_two_channels_snr_bars_side_by_side` | two channels: an SNR bar each, side by side, green and magenta when detected, grey when not |
| | `test_two_channels_in_the_data_bit_sweep` | two channels: a data-bit sweep each, stacked, channel 1's green above channel 2's magenta, one cursor |
| | `test_two_channels_in_the_iq_window` | two channels in the IQ window: channel 1's prompts green, channel 2's magenta, both white |
| | `test_config_every_nth_and_removed_keys` | `every_nth_superframe`; removed settings give a clear message |
| | `test_config_reports_missing_and_impossible_settings` | missing sections or keys and impossible values name the file and key |
| | `test_prn_list_keeps_listed_order` | PRN lists and ranges keep their order, duplicates dropped |
| `test_tracking.py` | `test_tracking_locks_and_measures_doppler` | latched 37 Hz off, the loops lock within 200 ms; tracked Doppler within 1 Hz |
| | `test_code_phase_error_below_a_tenth_chip` | the DLL follows the code, code Doppler included |
| | `test_prompt_signs_follow_the_bits` | once locked, the prompts lie on the I axis and their sign is the data bit |
| | `test_coasts_through_a_short_gap` | dropped superframes (100 ms): the channel coasts through, stays locked, keeps code, Doppler, data bits and its IQ history |
| | `test_channels_restart_individually` | a channel that gives up starts again on its own; the others run on undisturbed |
| | `test_history_is_one_subframe_in_signal_time` | 6 s of prompts filed by signal time (t mod 6 s); old entries gone after a wrap; the last second is the newest 1000 ms |
| | `test_restarts_after_a_long_gap` | a gap of more than a second starts the channel again, with a fresh IQ history |
| | `test_lost_satellite_unlocks` | when the satellite is gone, the channel stops within a second |
| | `test_relatch_on_code_disagreement` | two superframes in which acquisition sees another code phase: latch again there |
| | `test_block_correlation_matches_direct_sum` | the superframe-at-once correlation equals the textbook sample-by-sample sums (early, prompt, late) |
| | `test_tracking_single_precision` | the per-sample arrays stay complex64 / float32 |
| `test_navigation.py` | `test_parity_accepts_encoded_words_and_rejects_flips` | words encoded with IS-GPS-200 Table 20-XIV pass for every D29*/D30*; any single wrong bit fails |
| | `test_bit_sync_finds_the_edges` | the 20 ms bit edges are found from the sign changes, wherever the window starts |
| | `test_finds_the_preamble_in_either_polarity` | a subframe start is found at its millisecond, with TOW and subframe ID, also with all bits inverted |
| | `test_rejects_the_pattern_without_valid_parity` | the 8-bit pattern without valid TLM/HOW parity is not reported |
| | `test_subframe_sync_holds_moves_and_drops` | the subframe start is held while none is verifiable, moves to a newly verified one, and is dropped after 6 s without one |
| | `test_polarity_from_the_preamble` | the preamble tells whether a logic 1 arrives as +I or -I; unknown when its milliseconds are missing or do not match |
| | `test_common_subframe_start_needs_half_within_the_spread` | starts within the 20 ms spread of travel times form a group (also 6 s apart); the earliest of the biggest group is the common start |
| | `test_sweep_origin_is_set_only_once` | the sweep's origin is set the first time half of the satellites agree, and never changed |
| | `test_needs_complete_bits` | a missing millisecond inside the two words: no report; no history: nothing |
| `test_tracking_gpu.py` | `test_gpu_block_correlation_matches_cpu` | the same early/prompt/late sums on the GPU as with numpy, also for a subset of channels |
| | `test_gpu_tracking_matches_cpu` | a whole tracking run with GPU correlations: same lock, tracked Doppler and bit signs |
| | `test_tracking_falls_back_to_cpu` | a GPU that fails mid-run: one message, then numpy, same results |
| `test_correlator_gpu.py` | `test_gpu_superframes_match_cpu` | superframes from the GPU equal the CPU ones |
| | `test_gpu_peaks_match_cpu` | same peaks, Doppler, code phase, metric and SNR |
| | `test_gpu_picture_is_identical_to_cpu_picture` | same picture, byte for byte (linear), for both colour scales |
| | `test_gpu_two_channel_picture_matches_cpu` | two channels (green and magenta): the same picture on the GPU, byte for byte |
| | `test_gpu_max_hold_matches_cpu` | the max-hold gives the same pictures on the GPU |
| | `test_gpu_render_and_bgra_match_cpu` | picture and 32-bit window pixels equal the CPU ones |
| | `test_gpu_time_stamp_matches_cpu` | the time stamp gives the same picture on the GPU |
| | `test_gpu_iq_windows_match_cpu` | the IQ windows and data-bit sweeps (with preamble backdrops) are the same in the GPU picture |
| | `test_gpu_acquire_keeps_superframes_on_the_gpu` | superframes stay in GPU memory for the picture |
| | `test_gpu_search_all_prns` | the automatic PRN search works with the GPU correlator |
| | `test_cpu_forced_by_environment` | `GNSS_ACQ_DEVICE=cpu` selects the CPU path |
| | `test_falls_back_without_pytorch` | without PyTorch the CPU path is used, with the reason |
| `test_live_view.py` | `test_render_is_what_save_writes` | the window shows the same picture the BMP file holds |
| | `test_to_bgra_gives_the_screen_byte_order` | 32-bit pixels with the bytes B, G, R, A |
| | `test_slot_newest_picture_wins_and_waits_for_the_window` | hand-over: the newest picture wins, none is painted unseen |
| | `test_slot_take_wakes_up_when_a_picture_arrives` | the window wakes up when a picture arrives |
| | `test_window_size_follows_the_number_of_prns` | the window opens in the picture's shape, within the screen |
| | `test_status_line_is_centred_in_fullscreen` | the status line is centred in fullscreen and left-aligned in the window |
| | `test_falls_back_without_pygame` | without pygame-ce: no window, with the reason |
| | `test_falls_back_without_a_display_on_linux` | without a display: no window, with the reason |
| | `test_config_defaults` | defaults of `write_bitmaps` and `live_view` |
| | `test_config_rejects_the_old_fps_setting` | the removed `live_view_fps` gives a clear message |
| `test_iq_live.py` | `test_settings_are_sent_as_rtl_tcp_commands` | frequency, sample rate, gain, bias tee arrive as the right commands |
| | `test_automatic_gain_sends_no_gain_value` | `rtl_gain_db = auto` switches the tuner to automatic gain |
| | `test_blocks_are_the_same_as_from_a_recording` | live blocks equal what `IqFile` reads from the same bytes; the recording file gets every byte |
| | `test_too_slow_drops_the_oldest_whole_superframes` | a slow reader loses whole superframes, counted |
| | `test_every_nth_keeps_only_those_superframes` | time-lapse on a live stream |
| | `test_duration_and_read_frames` | `duration_s` ends the stream; frames for the PRN search |
| | `test_stream_ends_when_the_server_goes_away` | a lost server ends the run with a reason |
| | `test_clear_errors` | no server, a wrong server, no `rtl_tcp` program |
| | `test_input_level` | level in dBFS and clipped share |
| | `test_live_test_config_matches_the_shipped_config` | `gnss_acq_live.conf` has the same search and picture settings as `gnss_acq.conf`, but for its logarithmic colours |
| | `test_config_live_settings` | defaults of the `rtl_` settings; settings that cannot work live are refused |
| `test_cli.py` | `test_gnss_acq_from_config_to_csv_and_pictures` | the whole command on a synthetic recording: config, PRN search, `detections.csv`, BMPs |
| | `test_gnss_acq_reports_the_tracked_doppler` | tracking locks; `detections.csv` and the summary give the tracked Doppler next to the coarse one; off in a time-lapse |
| | `test_missing_recording_says_how_to_get_one` | a recording that is not there gives a clear message, not a traceback |
| | `test_gnss_acq_live_from_rtl_tcp` | the whole command with `source = rtl_tcp` against the stand-in server |
| `test_sample_recording.py` | `test_sample_is_250_ms_and_the_shipped_config_plays_it` | size and length of the sample; `gnss_acq.conf` points at it |
| | `test_automatic_search_finds_the_six_satellites` | `prns = auto` finds exactly the six real satellites, at their Doppler and code phase |
| | `test_every_superframe_detects_all_six` | all five superframes detect all six satellites |
| | `test_tracking_locks_all_six` | all six tracking channels lock; tracked Doppler within 3 Hz of the measured values |
| `test_license_headers.py` | `test_license_files_exist` | `LICENSE` and `NOTICE` are there |
| | `test_file_starts_with_the_license_header` | every source file starts with the Apache 2.0 header |
| | `test_config_files_have_no_license_header` | config files carry no license lines |
| | `test_tests_readme_lists_every_test` | every test is in the table above, and the table names no test that is gone |

## Not covered by tests

Checked by hand: the live view window itself (drawing, keys, fullscreen), reception
from a real RTL-SDR stick, and tracking real satellites over longer recordings. The GPU tests run on whichever GPU `detect_gpu()` finds and are
skipped without one; all of them have passed on Apple MPS and on NVIDIA CUDA.

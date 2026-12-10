# gady_uci

UC Irvine message network, as upstream GADY prepares it. The directory holds one file, `uci`,
copied from `../uci/` by the build step in `metadata.json`; `methods/gady/data_loader.py`
maps the directory name to GADY's internal name `uci` and runs GADY's own
`prepare_data.py` on it, which injects anomalous edges (inter-community
pairs found by spectral clustering) and splits the stream itself.

This is upstream's protocol, not the snapshot track's: the anomalies, split and
anomaly rate (`_ANOMALY_PER`) are GADY's, so its numbers here do not compare
with other methods' on `snap_uci_*`. It exists as the control that tells a
GADY failure on the track apart from a failure of GADY on the graph itself.

Format: Space-separated: source target weight timestamp (KONECT out.opsahl-ucsocial).

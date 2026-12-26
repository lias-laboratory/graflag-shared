# gady_btc_alpha

Bitcoin Alpha trust network, as upstream GADY prepares it. The directory holds one file, `soc-sign-bitcoinalpha.csv`,
copied from `../btc_alpha/` by the build step in `metadata.json`; `methods/gady/data_loader.py`
maps the directory name to GADY's internal name `btc_alpha` and runs GADY's own
`prepare_data.py` on it, which injects anomalous edges (inter-community
pairs found by spectral clustering) and splits the stream itself.

This is upstream's protocol, not the snapshot track's: the anomalies, split and
anomaly rate (`_ANOMALY_PER`) are GADY's, so its numbers here do not compare
with other methods' on `snap_btc_alpha_*`. It exists as the control that tells a
GADY failure on the track apart from a failure of GADY on the graph itself.

Format: CSV: source,target,rating,timestamp (SNAP soc-sign-bitcoinalpha).

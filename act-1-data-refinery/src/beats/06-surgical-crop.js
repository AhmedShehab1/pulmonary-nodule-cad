export default {
  shortTitle: 'The Surgical Crop',
  headline: 'Cut out what matters.',
  subtitle: 'Return signature: (candidate_t, pos_t, series_uid, center_irc)',
  metric: 'candidate_t : float32 (1, 32, 48, 48)',
  state: { stack: 0.25, nodule: 1, crop: 1 },
  camera: [0, 0.1, 5],
  lookAt: [0, -0.55, 0],
  delayed: [{ delayMs: 1100, state: { pull: 1, stack: 0, nodule: 0 }, durationMs: 2200 }],
  notes: `<b>Ct.getRawCandidate</b> converts center_xyz → center_irc and slices a fixed <code>width_irc</code> chunk centered on the candidate (production code also clamps slices that fall outside array bounds).<br><b>LunaDataset</b> subclasses <code>torch.utils.data.Dataset</code>, flattening candidates across all CTs (optional series_uid filter for debugging). Requires <code>__len__</code> (len of candidateInfo_list) and <code>__getitem__(ndx)</code>.<br><b>Returns:</b> (1) <code>candidate_t</code>: float32 (1, 32, 48, 48) = (C, D, H, W) after unsqueeze(0); (2) <code>pos_t</code>: torch.long [not isNodule, isNodule] as expected by nn.CrossEntropyLoss; (3) <code>series_uid</code> for traceability; (4) <code>center_irc</code> tensor of voxel coordinates.`,
};

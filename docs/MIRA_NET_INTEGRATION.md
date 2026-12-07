# MIRA-Net Integration

- Display name: **MIRA-Net** only.
- Release identifier: `MIRA_Net_v2_Final_Synthetic_Release_20261203`.
- Only the approved MIRA-Net model is integrated. No DC-Precheck model, adapter, package or workflow is included.
- Checkpoint SHA-256: `9f15c5fbbe7a01560055fc05d7a01f2396ba62c2df020243123572452925a69e`.
- Feature mode: `no_image`.
- Feature path uses multilingual-E5 text similarity, optional Other item-name similarity, event-time difference, and location distance. Image modality is explicitly masked off.
- Uploaded photos are private evidence for the user and are not sent to MIRA-Net.
- Backend category/subcategory gating occurs before ranking. Only ranked candidate order is returned to the UI; scores stay server-side.
- The supplied benchmark is synthetic. Its metrics are not live-user validation and must not be advertised as expected application accuracy.

// The host resolves one matching pipeline before allocating the model.
// Reject mixed build directories before any shape-specific dispatch.
#ifdef FIRE_SEGMENT8
kernel void na_shape_20m_8() {}
#elif defined(FIRE_COMPACT)
kernel void na_shape_20m_256() {}
#else
kernel void na_shape_3b_256() {}
#endif

pub struct EngineConfig {
    pub hash_size_mb: usize,
    pub _threads: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            hash_size_mb: 256,
            _threads: 1,
        }
    }
}

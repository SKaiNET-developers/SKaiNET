// The checkpoint tests train a small model twice with every optimizer. That takes about
// 0.4 s on a free machine, and several times as long on a CI runner that runs other browser
// tests at the same time, so a test sometimes exceeded Mocha's default limit of 2 s per test
// ("Error: Timeout of 2000ms exceeded") although no assertion failed. The limit below is far
// above the longest test; it does not slow down a run that passes.
config.set({
    client: {
        mocha: {
            timeout: 60000
        }
    }
});

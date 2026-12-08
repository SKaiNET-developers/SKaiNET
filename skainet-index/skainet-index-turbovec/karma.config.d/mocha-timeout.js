// The codebook tests solve a few dozen Lloyd-Max problems. On Wasm one small-dim solve takes
// about half a second (kotlin.math.pow is slow there), so a test with 15 of them exceeds
// Mocha's default limit of 2 s per test.
config.set({
    client: {
        mocha: {
            timeout: 60000
        }
    }
});

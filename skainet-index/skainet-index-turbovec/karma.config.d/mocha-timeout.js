// The codebook tests solve a few dozen Lloyd-Max problems. On Wasm one small-dim solve takes
// about half a second (kotlin.math.pow is slow there), so a test with 15 of them exceeds
// Mocha's default limit of 2 s per test.
//
// A test is synchronous: while it runs, the page answers nothing, the ping of Karma's socket
// included. On a busy machine a long test then exceeds Karma's ping timeout (5 s) and Karma
// drops the browser ("Disconnected, reconnect failed before timeout of 2000ms (ping timeout)"),
// which fails the task although no test failed. The limits below are far above the longest
// test; they do not slow down a run that passes.
config.set({
    client: {
        mocha: {
            timeout: 60000
        }
    },
    pingTimeout: 120000,
    browserDisconnectTimeout: 120000,
    browserNoActivityTimeout: 300000,
    browserDisconnectTolerance: 2
});

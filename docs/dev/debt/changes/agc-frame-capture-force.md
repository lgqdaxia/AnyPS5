# libSceAgcDriver

## add Functional

- [Forced frame capture start](../../../core/libs/prx/libSceAgcDriver/Execution/src/FrameRecorder.cpp) (libSceAgcDriver) - `APS5_FRAME_CAPTURE_FORCE` holds new guest calls at the recorder while it drains the driver, so a drain cannot finish when an accepted submission waits for a label that only a held call, or a title thread blocked behind one, would write; that attempt gives up after `APS5_FRAME_CAPTURE_FORCE_DRAIN_MS` without progress and the next boundary tries again (up to 60 times). A capture that records then stops, as for any capture, when GPU work in flight at a memory delta neither completes nor parks every busy queue within 10 s. Closes when: a forced capture of PPSA38500 in the world starts and replays.

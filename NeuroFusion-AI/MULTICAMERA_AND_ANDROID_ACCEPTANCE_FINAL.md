# Multi-Camera and Android Acceptance Plan

## Multi-camera acceptance

The codebase has camera source abstractions and camera registry APIs, but this archive does not claim production multi-camera orchestration or cross-camera re-identification.

Test on the exact camera/NVR models and target computer:

1. Connect one camera, then increase concurrency (2, 4, 8, etc.) until the target load is reached.
2. Run at least an 8-hour soak test at representative resolution/FPS.
3. Record per-camera FPS, frame age, dropped frames, reconnect count, CPU/GPU/RAM, disk writes and alert latency.
4. Disconnect/reconnect each camera independently and confirm other feeds continue.
5. Verify camera IDs, timestamps and event histories never cross-contaminate.
6. Test invalid credentials, unavailable RTSP endpoints, timeouts and network jitter.
7. Confirm a camera outage is shown as degraded/offline, not as an all-clear.
8. Test storage/database failure and recovery.
9. Do not claim person continuity across cameras: re-identification is not supplied as a validated feature.

Acceptance requires agreed minimum FPS/latency and zero cross-camera event attribution errors on the test plan.

## Android completion acceptance

`mobile-starter/` contains Kotlin starter source only. To produce a real Android deliverable:

1. Create a complete Android Studio Gradle project with pinned plugin/dependency versions.
2. Implement user login and short-lived per-user tokens; never embed a shared permanent API key.
3. Use HTTPS and certificate validation outside local development.
4. Implement camera/device dashboard, live status, alerts, event history and logout/session expiry.
5. Add secure token storage and avoid logging credentials or video URLs.
6. Handle offline mode, API errors, expired sessions and permission denial.
7. Test on supported Android versions and physical devices.
8. Run static analysis and dependency vulnerability checks.
9. Build, sign and verify APK/AAB; document signing-key custody and release process.

No signed APK/AAB is included in this final archive because a complete Gradle project, signing identity and target-device verification are not present.

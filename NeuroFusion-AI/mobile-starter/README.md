# Android starter (Kotlin + Jetpack Compose)

This is starter source, not a ready-to-install APK. Open/create a current Android Gradle project in Android Studio and place `MainActivity.kt` in its app source set. Add the INTERNET permission from `AndroidManifest-snippet.xml`. The default emulator URL `http://10.0.2.2:8000` points to the host computer.

The sample calls `/api/health`. Existing `X-API-Key` is only a development gate, not user authentication. Do not connect sensitive data until secure user login and per-user authorization exist. Use HTTPS outside local development.

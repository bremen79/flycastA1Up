// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
plugins {
    alias(libs.plugins.android.application)
}

fun gitVersionName(): String {
    providers.gradleProperty("releaseTag").orNull?.let { return it }
    return providers.exec {
        commandLine("git", "describe", "--tags", "--always")
    }.standardOutput.asText.get().trim()
}

val licenseAssets = layout.buildDirectory.dir("generated/flycastNotices")
val copyFlycastNotices by tasks.registering(Sync::class) {
    from(rootProject.file("../../LICENSE"), rootProject.file("../../NOTICE.md"))
    from(rootProject.file("../../LICENSES")) { into("LICENSES") }
    into(licenseAssets)
}

android {
    sourceSets.getByName("main").assets.srcDir(licenseAssets)

    namespace = "com.flycast.emulator"
    ndkVersion = "28.2.13676358"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.flycast.emulator.cabinet"
        minSdk = 29
        targetSdk = 29
        versionCode = 9
        versionName = gitVersionName()
        vectorDrawables.useSupportLibrary = true


        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    signingConfigs {
        getByName("debug") {
            storeFile = file("../debug.keystore")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    packaging {
        jniLibs {
            // not used
            excludes += "lib/*/libz.so"
            // This is necessary for libadrenotools custom driver loading
            useLegacyPackaging = true
        }
        resources {
            excludes += "META-INF/DEPENDENCIES"
        }
    }
}

tasks.named("preBuild") {
    dependsOn(copyFlycastNotices)
}

dependencies {
    implementation(libs.appcompat)
    implementation(libs.commons.lang3)
    implementation(libs.httpclient5)
    implementation(libs.slf4j.android)
    implementation(fileTree("libs") { include("*.aar", "*.jar") })
    implementation(libs.documentfile)
    testImplementation(libs.junit)
    androidTestImplementation(libs.espresso.core)
    androidTestImplementation(libs.ext.junit)
}
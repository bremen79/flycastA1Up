// Copyright (C) 2026 Francesco Orabona. SPDX-License-Identifier: GPL-2.0-or-later
package com.flycast.emulator;

import android.content.Context;
import android.content.SharedPreferences;
import android.os.Environment;
import android.util.Log;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.UUID;
import java.util.stream.Stream;

/** Resolve once before native initialization, never during a frame. */
final class SaveStorage {
    private static final String LEGACY_PATH = "removableDataDir";
    private static final String MARKER = "removableSaveMarker";

    static synchronized File prepare(Context context, SharedPreferences prefs, File home) throws IOException {
        File local = new File(home, "data");
        Files.createDirectories(local.toPath()); // also holds internal performance caches
        String marker = prefs.getString(MARKER, null);
        String legacy = prefs.getString(LEGACY_PATH, null);
        File first = null;
        for (File app : context.getExternalFilesDirs(null)) {
            if (app == null || !Environment.isExternalStorageRemovable(app)
                    || !Environment.MEDIA_MOUNTED.equals(Environment.getExternalStorageState(app)))
                continue;
            if (first == null)
                first = app;
            // Android can mount the same card at a different path after a restart.
            File shared = sharedRoot(app, context.getPackageName());
            File privateRoot = new File(app, "FlycastA1Up");
            for (File root : new File[] {privateRoot, shared}) {
                if (root == null)
                    continue;
                File data = new File(root, "data");
                if (!data.isDirectory() || !data.canWrite())
                    continue;
                if (marker != null && new File(data, marker).isFile())
                    return data;
                if (marker == null && data.getAbsolutePath().equals(legacy))
                    return remember(prefs, data);
            }
        }
        if (marker != null || legacy != null)
            throw new IOException("Reinsert the writable SD card containing your FlycastA1Up saves.");
        if (first != null) {
            File root = externalRoot(first, context.getPackageName());
            File data = new File(root, "data");
            if (!data.exists()) {
                // Publish only a complete tree. Never overwrite an existing SD save.
                Path stage = Files.createTempDirectory(root.toPath(), ".import-");
                try {
                    copyTree(local.toPath(), stage);
                    Files.move(stage, data.toPath());
                } finally {
                    if (Files.exists(stage))
                        removeStage(stage);
                }
            }
            return remember(prefs, data);
        }
        return local;
    }

    private static File remember(SharedPreferences prefs, File data) throws IOException {
        // Keep the random marker with the saves. Never persist a mount path or card name.
        String marker = ".flycast-" + UUID.randomUUID();
        if (!new File(data, marker).createNewFile()
                || !prefs.edit().remove(LEGACY_PATH).putString(MARKER, marker).commit())
            throw new IOException("Cannot select SD save directory " + data);
        return data;
    }

    private static File sharedRoot(File app, String pkg) {
        String suffix = "/Android/data/" + pkg + "/files";
        String path = app.getAbsolutePath();
        return path.endsWith(suffix)
                ? new File(path.substring(0, path.length() - suffix.length()), "FlycastA1Up") : null;
    }

    private static File externalRoot(File app, String pkg) throws IOException {
        File shared = sharedRoot(app, pkg);
        if (shared != null && (shared.isDirectory() || shared.mkdir()) && shared.canWrite())
            return shared;
        // Some Android builds forbid shared writes on secondary volumes.
        Log.i("flycast", "Using app-specific removable storage");
        File root = new File(app, "FlycastA1Up");
        Files.createDirectories(root.toPath());
        return root;
    }

    private static void copyTree(Path source, Path target) throws IOException {
        try (Stream<Path> entries = Files.list(source)) {
            for (Path from : (Iterable<Path>) entries::iterator) {
                String name = from.getFileName().toString();
                if ((name.endsWith(".bin") && (name.startsWith("sh4-v1-") || name.startsWith("segments-v1-")
                        || name.startsWith("hunks-v1-") || name.startsWith("pipelines-")
                        || name.endsWith("-pipelines-v1.bin"))) || name.equals("vulkan_pipeline.cache"))
                    continue;
                Path to = target.resolve(name);
                if (Files.isSymbolicLink(from))
                    throw new IOException("Cannot import symbolic link " + from);
                if (Files.isDirectory(from))
                    copyTree(from, Files.createDirectory(to));
                else
                    Files.copy(from, to);
            }
        }
    }

    private static void removeStage(Path dir) throws IOException {
        try (Stream<Path> entries = Files.list(dir)) {
            for (Path file : (Iterable<Path>) entries::iterator) {
                if (Files.isDirectory(file) && !Files.isSymbolicLink(file))
                    removeStage(file);
                else
                    Files.delete(file);
            }
        }
        Files.delete(dir);
    }
}

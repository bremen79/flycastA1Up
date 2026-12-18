// Copyright (C) 2026 Francesco Orabona. SPDX-License-Identifier: GPL-2.0-or-later
package com.flycast.emulator;

import android.util.Log;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.regex.Pattern;

/** Internal data also contains saves on cabinets without a removable card. */
final class PerformanceCache {
    private static final long LIMIT = 32L * 1024 * 1024;
    private static final Pattern NAME = Pattern.compile(
            "(?:(?:sh4-v1-[0-9]+-(?:boot|state|burst)|(?:segments|hunks)-v1-[0-9]+"
            + "|pipelines-(?:n2-(?:ordered|group|rtt)-)?v1-[0-9]+|.+-pipelines-v1)\\.bin"
            + "|vulkan_pipeline\\.cache)(?:\\.tmp)?");
    private static boolean checked;

    static boolean isCache(String name) {
        return NAME.matcher(name).matches();
    }

    private static final class Entry {
        final File file;
        final long bytes;
        final long lastUsed;

        Entry(File file, BasicFileAttributes attributes) {
            this.file = file;
            // Budget entire 4 KiB blocks, including small hint files.
            bytes = (attributes.size() + 4095L) & ~4095L;
            lastUsed = attributes.lastModifiedTime().toMillis();
        }
    }

    // Activity recreation must not race an active reader or temporary writer.
    static synchronized void trimOnStartup(File directory) {
        if (checked)
            return;
        checked = true;
        try {
            if (Files.isSymbolicLink(directory.toPath()))
                return;
            File[] files = directory.listFiles();
            if (files == null)
                return;
            ArrayList<Entry> entries = new ArrayList<>();
            long total = 0;
            for (File file : files) {
                if (!isCache(file.getName()))
                    continue;
                BasicFileAttributes attr = Files.readAttributes(file.toPath(),
                        BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
                if (attr.isRegularFile()) {
                    Entry entry = new Entry(file, attr);
                    entries.add(entry);
                    total += entry.bytes;
                }
            }
            if (total <= LIMIT)
                return;
            entries.sort(Comparator.comparingLong((Entry e) -> e.lastUsed)
                    .thenComparing(e -> e.file.getName()));
            long before = total;
            for (Entry entry : entries) {
                if (entry.file.delete())
                    total -= entry.bytes;
                if (total <= LIMIT)
                    break;
            }
            Log.i("flycast", "Performance cache trim: " + before + " -> " + total + " bytes");
        } catch (IOException | SecurityException e) {
            // Cleanup is optional. Storage initialization must still proceed.
            Log.w("flycast", "Cannot trim performance caches", e);
        }
    }
}

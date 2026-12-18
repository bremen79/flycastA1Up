# FlycastA1Up

FlycastA1Up is an independent fork of [Flycast](https://github.com/flyinghead/flycast) for the Android-based **Arcade1Up Yoga Flame** cabinet. It targets the cabinet’s 32-bit ARM environment and Mali-G52 GPU.

## Getting started

1. Install the APK on your cabinet and open **FlycastA1Up**.
2. Allow storage access and add your games folder under **Settings → General → Content Location**.
3. Check **Settings → Controls**. In menus, move the joystick to navigate, press **A** to select and **B** to go back. You can change gameplay controls separately.

The native Mali renderer runs games at 640 × 480. Choose **Automatically set** under video sorting for per-triangle sorting on NAOMI and fast per-strip rendering on NAOMI 2. Fast geometry can change clipping or shading. The optional **zfast-crt** filter adds scanlines and a display mask.

Supply your own games and BIOS files.

## Button shortcuts

You can use button combinations for emulator actions such as Menu, Pause, Save State and Load State. Each game button takes a single input. You can’t assign several game buttons to one cabinet button.

To use **Live** for Coin and **Live + P1** for the menu, open **Settings → Controls**, select **Map** beside the player 1 controller and choose **Arcade Controls**.

1. Under **System Buttons**, select **Map** beside **Coin** and press **Live**.
2. Under **Emulator**, select **Map** beside **Menu**. Hold **Live**, press **P1**, then release both buttons.
3. Leave **Sequential** checked to require Live first, or uncheck it to allow either order. Select **Done** to save.

Pressing **Live** sends Coin immediately, so opening the menu this way can also add a credit.

## Saves and SD card storage

FlycastA1Up uses a writable SD card for save states, VMU saves, arcade memory, BIOS files and game artwork by default. Settings, controller mappings and performance caches stay on internal storage. Custom paths take precedence. At startup, FlycastA1Up trims internal performance caches to 32 MiB by removing the least recently used entries first.

Android assigns each card a mount path. FlycastA1Up detects it automatically. Both paths below start at the root of your card.

- `Android/data/com.flycast.emulator.cabinet/files/FlycastA1Up/data/` when Android restricts shared writes.
- `FlycastA1Up/data/` when Android allows shared writes.

FlycastA1Up copies existing internal data only if the destination folder does not already exist. Keep the hidden `.flycast-…` file with your saves. It lets FlycastA1Up recognize the save folder even if Android changes the card’s mount path.

**Before uninstalling, copy the latest data folder to a location outside `Android/data/`.** Android can delete the app-specific folder even on a removable card.

## Credits and license

**FlycastA1Up developer** — Francesco Orabona. Copyright © 2026 Francesco Orabona for the original contributions to this fork.

**Original Flycast** — [flyinghead and the Flycast contributors](https://github.com/flyinghead/flycast), building on [reicast](https://github.com/skmp/reicast-emulator). All existing copyrights and license notices remain in effect.

[Copyright and licensing details](NOTICE.md) · [Upstream GPLv2 text](LICENSE) · [GPLv3 text](LICENSES/GPL-3.0.txt)

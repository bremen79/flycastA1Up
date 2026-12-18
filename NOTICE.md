# FlycastA1Up credits and licensing

## FlycastA1Up

Developer and maintainer — Francesco Orabona

Copyright © 2026 Francesco Orabona for original contributions to FlycastA1Up.

This independent fork adapts Flycast for the Android-based Arcade1Up Yoga Flame cabinet. The 2026-12-18 source snapshot includes a native Mali-G52 renderer, ARM and audio optimizations, cartridge handling, cabinet controls and Android packaging changes.

Francesco Orabona’s original contributions to FlycastA1Up are available under the GNU General Public License, version 2 or, at your option, any later version (GPL-2.0-or-later). See the [GPL version 2 text](LICENSE). The software is provided without warranty, to the extent permitted by applicable law.

## Upstream and third-party contributions

[Flycast](https://github.com/flyinghead/flycast) was developed by flyinghead and the Flycast contributors. It derives from [reicast](https://github.com/skmp/reicast-emulator). The fork is based on [upstream commit 3ca60892](https://github.com/flyinghead/flycast/commit/3ca60892cc2d852cec41a49f9398ec0cf22ed15b).

All original copyrights belong to their respective holders. Flycast includes the GNU GPL version 2 text. Many source files explicitly permit later versions. Refer to each file’s license notice for its terms. The grant for the fork’s original contributions does not change any upstream or third-party license.

- The [CRT shader](core/rend/mali/shaders/crt.frag) adapts [zfast-crt](https://github.com/libretro/glsl-shaders/blob/master/crt/shaders/zfast_crt.glsl), copyright © 2017 Greg Hogan (SoltanGris42), under GPL-2.0-or-later.
- The native GPU programs in [core/rend/mali](core/rend/mali/) include compiled forms of the [shader sources](core/rend/mali/shaders/). Their source notices apply to the compiled forms.
- The Android audio backend links [Oboe](https://github.com/google/oboe/tree/a81bb9f87d4105b84b682685d3bfbb5beca371d1), distributed under the [Apache License 2.0](LICENSES/Apache-2.0.txt).
- Other components retain their own terms. See the notices in the source tree and the dependencies listed in [.gitmodules](.gitmodules).

## Android build and source

The intended license for the combined Android release is the [GNU GPL version 3](LICENSES/GPL-3.0.txt). Original contributions by Francesco Orabona retain the GPL-2.0-or-later grant above. Each upstream and third-party file retains its existing terms. This notice does not grant additional rights over third-party material.

- xBRZ by Zenju is under GPLv3. The build uses the GPLv3 option for picoTCP. The [third-party notices](LICENSES/third-party/) include the dependency terms and credits. Portions of this software are copyright © 1996–2026 The FreeType Project (www.freetype.org). All rights reserved.
- The [Android dependency list](LICENSES/android/runtime.txt) records the release classpath before shrinking. [Apache component notices](LICENSES/android/) accompany the Apache license. SLF4J is under the MIT license.
- The font files have separate notices for the Roboto fonts, Font Awesome Free, the X11 fonts, Neep, Terminus Font, GNU Unifont and the Project X0213 mapping. The bitmap converters are in [fonts](fonts/).
- The [releases page](https://github.com/bremen79/flycastA1Up/releases) is the distribution point for APKs and matching source. Use the corresponding source archive attached to the same release for the pinned dependency sources, including libjuice under MPL 2.0, and the additional build inputs. See BUILD.md, shader-source/README.md and font-source/README.md in that archive. The shader compiler runs on the build host.

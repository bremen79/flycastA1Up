cmrc_add_resource_library(flycast-resources ALIAS flycast::res NAMESPACE flycast)

cmrc_add_resources(flycast-resources
        WHENCE resources
        resources/flash/alienfnt.nvmem.zip	# network settings
        resources/flash/gunsur2.nvmem.zip
        resources/flash/mazan.nvmem.zip		# free play, calibrated
        resources/flash/otrigger.nvmem.zip
        resources/flash/wldkicks.nvmem.zip	# free play
        resources/flash/wldkicksj.nvmem.zip	# free play
        resources/flash/wldkicksu.nvmem.zip	# free play
        resources/flash/f355.nvmem.zip		# printer on
        resources/flash/f355twin.nvmem.zip	# printer on
        resources/flash/f355twn2.nvmem.zip	# printer on
        resources/flash/dirtypig.nvmem.zip	# 4 players
        resources/flash/dirtypig.nvmem2.zip
        resources/flash/vf4.nvmem.zip		# card all day, stage select
        resources/flash/vf4evob.nvmem.zip	# card all day, stage select
        resources/flash/vf4tuned.nvmem.zip  # card all day, stage select, 45 sec time limit, 3 match
        resources/flash/magicpop.nvmem.zip	# debug: comm and all errors disabled
        resources/flash/ochaken.nvmem.zip	# debug: comm and all errors disabled
        resources/flash/puyomedal.nvmem.zip	# debug: comm and all errors disabled
        resources/flash/unomedal.nvmem.zip	# debug: comm and all errors disabled
        resources/flash/westdrmg.nvmem.zip	# debug: comm and all errors disabled
        resources/flash/smarinef.nvmem.zip	# standard cabinet
        resources/picture/f355_print_template.png)

cmrc_add_resources(flycast-resources
        fonts/printer_ascii8x16.bin.zip
        fonts/printer_ascii12x24.bin.zip
        fonts/printer_kanji16x16.bin.zip
        fonts/printer_kanji24x24.bin.zip)

if(NOT LIBRETRO)
    cmrc_add_resources(flycast-resources
            fonts/Roboto-Medium.ttf.zip
            fonts/Roboto-Bold.ttf.zip
            fonts/fa-solid-900.ttf.zip)
    if(ANDROID OR IOS)
        cmrc_add_resources(flycast-resources
                WHENCE resources
                resources/picture/buttons.png
                resources/picture/buttons-arcade.png)
    endif()
endif()

cmrc_add_resources(flycast-resources fonts/biosfont.bin.zip)

# FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
set(catalog_root "${CMAKE_CURRENT_SOURCE_DIR}/resources")
if(FLYCAST_MALI_G52)
    set(catalog_root "${CMAKE_CURRENT_BINARY_DIR}/cabinet-resources")
endif()
foreach(lang IN ITEMS fr hu ja pt_BR sv zh_CN zh_HK zh_TW)
    set(catalog "${catalog_root}/i18n/${lang}.po")
    if(FLYCAST_MALI_G52)
        # The APK embeds whole PO files, including strings excluded by the C++ preprocessor.
        set(source_po "${CMAKE_CURRENT_SOURCE_DIR}/resources/i18n/${lang}.po")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_po}")
        file(READ "${source_po}" translations)
        string(REGEX REPLACE
            "(#[^\n]*\n)*msgid \"(Anisotropic Filtering|Higher values make textures viewed at oblique angles[^\n]*)\"\nmsgstr [^\n]*(\n\"[^\n]*\")*\n"
            "" translations "${translations}")
        file(GENERATE OUTPUT "${catalog}" CONTENT "${translations}")
    endif()
    cmrc_add_resources(flycast-resources WHENCE "${catalog_root}" "${catalog}")
endforeach()

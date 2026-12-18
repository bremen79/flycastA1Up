# FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
target_include_directories(${PROJECT_NAME} PRIVATE ./)
target_sources(${PROJECT_NAME} PRIVATE
			android_gamepad.h
			android_input.cpp
			android_keyboard.h
			android_locale.h
			android_storage.h
			Android.cpp
			http_client.h
			i18n.cpp
			jni_util.h
			swappygl.cpp
			$<$<BOOL:${USE_VULKAN}>:swappyvk.cpp>)

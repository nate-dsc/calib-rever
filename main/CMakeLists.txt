# Placa: o board_config.h vem do app_v2 (../app_v2/boards/<BOARD>/), o mesmo da produção. Assim a identidade
# (BOARD_ID, BOARD_NAME, BOARD_LED_RGB) e os flips da câmera são os da placa (idf.py -DBOARD=A build)
set(BOARD "A" CACHE STRING "Pacote de placa em app_v2/boards/")
set(APP_V2_DIR "${CMAKE_CURRENT_LIST_DIR}/../../app_v2" CACHE PATH "Projeto app_v2 (dono dos board_config.h)")
get_filename_component(BOARD_DIR "${APP_V2_DIR}/boards/${BOARD}" ABSOLUTE)
# A expansão de requisitos do IDF não recebe -DBOARD e para no idf_component_register: só confere na build de verdade
if(NOT CMAKE_BUILD_EARLY_EXPANSION)
    if(NOT EXISTS "${BOARD_DIR}/board_config.h")
        message(FATAL_ERROR "${BOARD_DIR}/board_config.h não existe (placas: A, B; APP_V2_DIR=${APP_V2_DIR})")
    endif()
    message(STATUS "Placa: ${BOARD} (${BOARD_DIR}/board_config.h)")
endif()

idf_component_register(
    SRCS "status_led.cpp" "main.cpp" "usb_link.cpp" "camera.cpp" "l5cx.cpp" "capture.cpp" "stream.cpp"
         "${APP_V2_DIR}/shared/board_calib.cpp" # calibração na NVS, a mesma partição e o mesmo formato do app_v2
    INCLUDE_DIRS "." "${APP_V2_DIR}/shared" "${BOARD_DIR}"
    REQUIRES esp_system esp_psram heap esp_timer esp_rom esp_driver_usb_serial_jtag
             esp_driver_i2c esp_driver_gpio esp_driver_rmt nvs_flash
)

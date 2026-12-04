#include "usb_link.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "driver/usb_serial_jtag.h"
#include "esp_log.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "app_config.h"
#include "board_calib.h"
#include "camera.h"
#include "capture.h"
#include "l5cx.h"
#include "status_led.h"
#include "stream.h"

static const char *TAG = "usb_link";

#define USB_TX_CHUNK 2048
#define USB_TX_MUTEX_TIMEOUT_MS (2 * USB_TX_TIMEOUT_MS)

typedef struct __attribute__((packed)) {
    uint32_t magic_start;
    uint16_t kind;
    uint16_t status;
    uint32_t payload_len;
} usb_response_header_t;

typedef struct __attribute__((packed)) {
    uint32_t crc32;
    uint32_t magic_end;
} usb_response_trailer_t;

typedef struct __attribute__((packed)) {
    uint16_t img_w;
    uint16_t img_h;
    uint16_t win_x;
    uint16_t win_y;
    uint16_t win_w;
    uint16_t win_h;
    int16_t skew_ms;
    uint16_t tof_samples;
    uint32_t jpeg_len;
} usb_frame_header_t;

static SemaphoreHandle_t xUsbTxMutex = NULL;

static bool usb_write_all(const void *data, size_t len, uint32_t timeout_ms)
{
    const uint8_t *bytes = (const uint8_t *)data;
    size_t sent = 0;

    while (sent < len) {
        size_t chunk = len - sent;
        if (chunk > USB_TX_CHUNK) {
            chunk = USB_TX_CHUNK;
        }

        int written = usb_serial_jtag_write_bytes(bytes + sent, chunk, pdMS_TO_TICKS(timeout_ms));
        if (written <= 0) {
            return false; // host desconectado ou sem consumir os dados
        }
        sent += written;
    }
    return true;
}

/**
 * Envia uma resposta completa, com o mutex de TX: pacotes de tarefas diferentes nunca se misturam.
 * @param wait_done  Espera o host consumir tudo (comandos); o stream não espera, para intercalar pacotes.
 */
static esp_err_t usb_send_response_ex(usb_kind_t kind, usb_status_t status, const usb_segment_t *segments, int count,
                                      uint32_t timeout_ms, bool wait_done)
{
    uint32_t payload_len = 0;
    uint32_t crc = 0;
    for (int i = 0; i < count; i++) {
        payload_len += segments[i].len;
        crc = esp_rom_crc32_le(crc, (const uint8_t *)segments[i].data, segments[i].len);
    }

    usb_response_header_t header = {
        .magic_start = USB_FRAME_MAGIC_START,
        .kind = (uint16_t)kind,
        .status = (uint16_t)status,
        .payload_len = payload_len,
    };
    usb_response_trailer_t trailer = {
        .crc32 = crc,
        .magic_end = USB_FRAME_MAGIC_END,
    };

    if (xSemaphoreTake(xUsbTxMutex, pdMS_TO_TICKS(USB_TX_MUTEX_TIMEOUT_MS)) != pdTRUE) {
        return ESP_ERR_TIMEOUT;
    }

    bool ok = usb_write_all(&header, sizeof(header), timeout_ms);
    for (int i = 0; ok && i < count; i++) {
        ok = usb_write_all(segments[i].data, segments[i].len, timeout_ms);
    }
    if (ok) {
        ok = usb_write_all(&trailer, sizeof(trailer), timeout_ms);
    }

    esp_err_t ret = ok ? ESP_OK : ESP_ERR_TIMEOUT;
    if (ok && wait_done) {
        ret = usb_serial_jtag_wait_tx_done(pdMS_TO_TICKS(timeout_ms));
    }

    xSemaphoreGive(xUsbTxMutex);

    return ret;
}

static esp_err_t usb_send_response(usb_kind_t kind, usb_status_t status, const usb_segment_t *segments, int count)
{
    return usb_send_response_ex(kind, status, segments, count, USB_TX_TIMEOUT_MS, true);
}

esp_err_t usb_link_send_stream(usb_kind_t kind, usb_status_t status, const usb_segment_t *segments, int count)
{
    return usb_send_response_ex(kind, status, segments, count, STREAM_TX_TIMEOUT_MS, false);
}

esp_err_t usb_link_send_error(usb_kind_t kind, usb_status_t status)
{
    return usb_send_response(kind, status, NULL, 0);
}

esp_err_t usb_link_send_frame(const camera_window_t *window,
                              int16_t skew_ms,
                              const uint8_t *jpeg,
                              size_t jpeg_len,
                              const l5cx_result_t *tof)
{
    usb_frame_header_t header = {
        .img_w = window->out_w,
        .img_h = window->out_h,
        .win_x = window->start_x,
        .win_y = window->start_y,
        .win_w = window->src_w,
        .win_h = window->src_h,
        .skew_ms = skew_ms,
        .tof_samples = (uint16_t)tof->samples,
        .jpeg_len = (uint32_t)jpeg_len,
    };
    usb_segment_t segments[] = {
        {&header, sizeof(header)},
        {jpeg, jpeg_len},
        {tof->distance_mm, TOF_ZONES * sizeof(int16_t)},
        {tof->target_status, TOF_ZONES * sizeof(uint8_t)},
        {tof->std_01mm, TOF_ZONES * sizeof(uint16_t)},
        {tof->n_valid, TOF_ZONES * sizeof(uint8_t)},
    };
    int count = sizeof(segments) / sizeof(segments[0]);
    if (tof->samples <= 1) {
        count -= 2; // formato de uma leitura só, igual ao da versão 1
    }
    return usb_send_response(USB_KIND_FRAME, USB_STATUS_OK, segments, count);
}

/** Acrescenta texto formatado ao JSON; false se não couber. */
static bool json_append(char *json, size_t cap, int *pos, const char *fmt, ...) __attribute__((format(printf, 4, 5)));

static bool json_append(char *json, size_t cap, int *pos, const char *fmt, ...)
{
    if (*pos < 0 || (size_t)*pos >= cap) {
        return false;
    }
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(json + *pos, cap - *pos, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)(*pos + n) >= cap) {
        *pos = -1;
        return false;
    }
    *pos += n;
    return true;
}

static void json_floats(char *json, size_t cap, int *pos, const char *name, const float *values, int count)
{
    json_append(json, cap, pos, ",\"%s\":[", name);
    for (int i = 0; i < count; i++) {
        json_append(json, cap, pos, "%s%.9g", i ? "," : "", (double)values[i]);
    }
    json_append(json, cap, pos, "]");
}

/**
 * Identidade da placa e calibração em uso (NVS ou board_config.h compilado). O host usa para saber qual porta
 * é A e qual é B e para avisar quando a calibração da placa difere do board_config.h em disco.
 */
static void info_append_board(char *json, size_t cap, int *pos)
{
    const board_calib_t *calib = board_calib_get();
    json_append(json, cap, pos,
                ",\"board_id\":%d,\"board_name\":\"%s\",\"led_rgb\":%u,\"calib_id\":%u,"
                "\"calib_source\":\"%s\",\"calib_fallback\":\"%s\",\"calib_id_firmware\":%u,\"calib_store\":true,"
                "\"crop_ref\":{\"w\":%d,\"h\":%d,\"x\":%d,\"y\":%d,\"size\":%d},"
                "\"l5cx_vflip\":%d,\"l5cx_hflip\":%d,\"has_intrinsics\":%d,\"has_pose\":%d",
                BOARD_ID, BOARD_NAME, (unsigned)BOARD_LED_RGB, (unsigned)calib->calib_id,
                board_calib_source() == BOARD_CALIB_SOURCE_NVS ? "nvs" : "firmware", board_calib_fallback_reason(),
                (unsigned)board_calib_firmware_id(),
                calib->ref_width, calib->ref_height, calib->ref_x, calib->ref_y, calib->ref_size,
                calib->l5cx_vflip, calib->l5cx_hflip, calib->has_intrinsics, calib->has_pose);
    json_floats(json, cap, pos, "intr", calib->intr, 4);
    json_floats(json, cap, pos, "dist", calib->dist, 5);
    json_floats(json, cap, pos, "pose_r", calib->pose_r, 9);
    json_floats(json, cap, pos, "pose_t", calib->pose_t, 3);
}

static void usb_send_info(void)
{
    static char json[1536]; // estático: só a vTaskUSB chama, e o pior caso (~870 bytes) não cabe com folga na pilha
    int len = snprintf(json, sizeof(json),
                       "{\"version\":\"%s\",\"sensor_w\":%d,\"sensor_h\":%d,"
                       "\"isp_offset_x\":%d,\"isp_offset_y\":%d,\"isp_total_x\":%d,\"isp_total_y\":%d,"
                       "\"camera_vflip\":%d,\"camera_hflip\":%d,\"crop_size\":%d,"
                       "\"full_w\":%d,\"full_h\":%d,\"jpeg_quality\":%d,\"xclk_hz\":%d,"
                       "\"tof_ranging_hz\":%d,\"tof_flips_applied\":false,"
                       "\"frame_format\":%d,\"tof_samples_max\":%d,\"stream\":true,\"identify\":true",
                       CALIB_FIRMWARE_VERSION, CAMERA_SENSOR_WIDTH, CAMERA_SENSOR_HEIGHT,
                       OV5640_ISP_OFFSET_X, OV5640_ISP_OFFSET_Y, OV5640_TOTAL_X, OV5640_TOTAL_Y,
                       board_calib_get()->camera_vflip, board_calib_get()->camera_hflip, CROP_SIZE,
                       CALIB_FULL_WIDTH, CALIB_FULL_HEIGHT, CALIB_JPEG_QUALITY, CAMERA_XCLK_HZ,
                       L5CX_RANGING_FREQ_HZ, CALIB_FRAME_FORMAT, TOF_SAMPLES_MAX);
    if (len > 0 && len < (int)sizeof(json)) {
        info_append_board(json, sizeof(json), &len);
        json_append(json, sizeof(json), &len, "}");
    }
    if (len < 0 || len >= (int)sizeof(json)) {
        usb_link_send_error(USB_KIND_INFO, USB_STATUS_NO_MEM);
        return;
    }

    usb_segment_t segment = {json, (size_t)len};
    if (usb_send_response(USB_KIND_INFO, USB_STATUS_OK, &segment, 1) != ESP_OK) {
        ESP_LOGE(TAG, "Falha ao enviar INFO");
    }
}

/**
 * BENCH: kb·1024 bytes de padrão fixo, para medir a banda do USB. O payload é o mesmo bloco repetido.
 */
static void usb_send_bench(long kb)
{
    static uint8_t block[1024];
    for (size_t i = 0; i < sizeof(block); i++) {
        block[i] = (uint8_t)(i * 7 + 3);
    }

    static usb_segment_t segments[USB_BENCH_MAX_KB]; // estático: não cabe na pilha da vTaskUSB
    for (long i = 0; i < kb; i++) {
        segments[i] = {block, sizeof(block)};
    }

    int64_t start_us = esp_timer_get_time();
    esp_err_t err = usb_send_response(USB_KIND_BENCH, USB_STATUS_OK, segments, (int)kb);
    unsigned elapsed_ms = (unsigned)((esp_timer_get_time() - start_us) / 1000);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Falha ao enviar BENCH: %s", esp_err_to_name(err));
    } else {
        ESP_LOGI(TAG, "BENCH: %ld kB em %u ms", kb, elapsed_ms);
    }
}

/**
 * Lê até max inteiros decimais não negativos separados por espaços.
 * @return Quantidade lida, ou -1 se a linha tem outra coisa ou mais de max valores.
 */
static int parse_uints(const char *p, long *values, int max)
{
    int count = 0;
    while (1) {
        while (*p == ' ') {
            p++;
        }
        if (*p == '\0') {
            return count;
        }
        if (*p < '0' || *p > '9' || count == max) {
            return -1;
        }
        char *end = NULL;
        long value = strtol(p, &end, 10);
        if (*end != ' ' && *end != '\0') {
            return -1;
        }
        if (value > 65535) {
            return -1;
        }
        values[count++] = value;
        p = end;
    }
}

/**
 * Janela do CAPTURE_CROP: x, y e lado inteiros e pares, janela dentro do sensor e lado >= CROP_SIZE.
 */
static bool crop_window(long x, long y, long side, camera_window_t *window)
{
    if ((x % 2) || (y % 2) || (side % 2) || side < CROP_SIZE ||
        x + side > CAMERA_SENSOR_WIDTH || y + side > CAMERA_SENSOR_HEIGHT) {
        return false;
    }

    window->start_x = (uint16_t)x;
    window->start_y = (uint16_t)y;
    window->src_w = (uint16_t)side;
    window->src_h = (uint16_t)side;
    window->out_w = CROP_SIZE;
    window->out_h = CROP_SIZE;
    return true;
}

/**
 * Argumentos de CAPTURE_FULL [n] e CAPTURE_CROP <x> <y> <lado> [n].
 */
static bool parse_capture(const char *args, bool crop, camera_window_t *window, int *tof_samples)
{
    long values[4];
    int count = parse_uints(args, values, crop ? 4 : 1);
    int window_args = crop ? 3 : 0;
    if (count != window_args && count != window_args + 1) {
        return false;
    }
    if (crop && !crop_window(values[0], values[1], values[2], window)) {
        return false;
    }

    *tof_samples = 1;
    if (count == window_args + 1) {
        long samples = values[window_args];
        if (samples < 1 || samples > TOF_SAMPLES_MAX) {
            return false;
        }
        *tof_samples = (int)samples;
    }
    return true;
}

static bool command_matches(const char *line, const char *command, const char **args)
{
    size_t len = strlen(command);
    if (strncmp(line, command, len) != 0 || (line[len] != '\0' && line[len] != ' ')) {
        return false;
    }
    *args = line + len;
    return true;
}

/**
 * CALIB_SET <hex> ou CALIB_CLEAR, com a captura já reservada pelo chamador. Responde kind CALIB.
 */
static void usb_handle_calib(bool set, const char *args)
{
    const char *why = "";
    board_calib_result_t result;
    if (set) {
        while (*args == ' ') {
            args++;
        }
        result = board_calib_store_hex(args, &why);
    } else {
        result = (*args == '\0') ? board_calib_clear(&why) : BOARD_CALIB_ERR_FORMAT;
    }

    usb_status_t status = USB_STATUS_OK;
    switch (result) {
    case BOARD_CALIB_OK:
        camera_request_reconfigure(); // flips novos na próxima captura ou stream
        break;
    case BOARD_CALIB_ERR_FORMAT:
        status = USB_STATUS_CALIB_FORMAT;
        break;
    case BOARD_CALIB_ERR_CRC:
        status = USB_STATUS_CALIB_CRC;
        break;
    case BOARD_CALIB_ERR_WRONG_BOARD:
        status = USB_STATUS_CALIB_WRONG_BOARD;
        break;
    case BOARD_CALIB_ERR_INVALID:
        status = USB_STATUS_CALIB_INVALID;
        break;
    default:
        status = USB_STATUS_CALIB_STORAGE;
        break;
    }
    if (status != USB_STATUS_OK) {
        ESP_LOGW(TAG, "%s recusado: %s", set ? "CALIB_SET" : "CALIB_CLEAR", why);
    }
    usb_send_response(USB_KIND_CALIB, status, NULL, 0);
}

/**
 * Argumentos de STREAM [800|1600] [q]: sensor inteiro, escalado para a largura pedida.
 */
static bool parse_stream(const char *args, camera_window_t *window, int *quality)
{
    long values[2];
    int count = parse_uints(args, values, 2);
    if (count < 0) {
        return false;
    }

    long width = (count >= 1) ? values[0] : CALIB_FULL_WIDTH;
    if (width != CALIB_FULL_WIDTH && width != STREAM_HALF_WIDTH) {
        return false;
    }
    *quality = CALIB_JPEG_QUALITY;
    if (count == 2) {
        if (values[1] < STREAM_QUALITY_MIN || values[1] > STREAM_QUALITY_MAX) {
            return false;
        }
        *quality = (int)values[1];
    }

    window->start_x = 0;
    window->start_y = 0;
    window->src_w = CAMERA_SENSOR_WIDTH;
    window->src_h = CAMERA_SENSOR_HEIGHT;
    window->out_w = (uint16_t)width;
    window->out_h = (uint16_t)(width * CALIB_FULL_HEIGHT / CALIB_FULL_WIDTH);
    return true;
}

static void usb_handle_line(const char *line)
{
    usb_kind_t kind;
    const char *args = NULL;
    bool crop = false;
    bool calib_set = false;
    if (strcmp(line, "STOP") == 0) {
        // Quem responde é a tarefa do stream, com STREAM_END; sem stream, responde aqui
        if (!stream_request_stop()) {
            stream_send_idle_end();
        }
        return;
    }

    if (strcmp(line, "IDENTIFY") == 0) {
        // Não depende do pipeline: responde mesmo com uma captura em andamento (o mutex de TX separa os pacotes)
        status_led_identify();
        usb_send_response(USB_KIND_IDENTIFY, USB_STATUS_OK, NULL, 0);
        return;
    }

    if (strcmp(line, "INFO") == 0) {
        kind = USB_KIND_INFO;
    } else if (command_matches(line, "BENCH", &args)) {
        kind = USB_KIND_BENCH;
    } else if (command_matches(line, "STREAM", &args)) {
        kind = USB_KIND_STREAM_END;
    } else if (command_matches(line, "CAPTURE_FULL", &args)) {
        kind = USB_KIND_FRAME;
    } else if (command_matches(line, "CAPTURE_CROP", &args)) {
        kind = USB_KIND_FRAME;
        crop = true;
    } else if (command_matches(line, "CALIB_SET", &args)) {
        kind = USB_KIND_CALIB;
        calib_set = true;
    } else if (command_matches(line, "CALIB_CLEAR", &args)) {
        kind = USB_KIND_CALIB;
    } else {
        return; // qualquer outra linha é ignorada
    }

    if (!capture_try_begin()) {
        ESP_LOGW(TAG, "Comando recusado: captura em andamento");
        usb_link_send_error(kind, USB_STATUS_BUSY);
        return;
    }

    if (kind == USB_KIND_INFO) {
        usb_send_info();
        capture_end();
        return;
    }

    if (kind == USB_KIND_CALIB) {
        usb_handle_calib(calib_set, args); // com a captura reservada: nada usa os flips enquanto mudam
        capture_end();
        return;
    }

    if (kind == USB_KIND_BENCH) {
        long kb = 0;
        if (parse_uints(args, &kb, 1) != 1 || kb < 1 || kb > USB_BENCH_MAX_KB) {
            usb_link_send_error(kind, USB_STATUS_INVALID_ARG);
        } else {
            usb_send_bench(kb);
        }
        capture_end();
        return;
    }

    if (kind == USB_KIND_STREAM_END) {
        camera_window_t stream_window = {};
        int quality = CALIB_JPEG_QUALITY;
        if (!parse_stream(args, &stream_window, &quality)) {
            ESP_LOGW(TAG, "Argumentos inválidos: %s", line);
            usb_link_send_error(kind, USB_STATUS_INVALID_ARG);
            capture_end();
            return;
        }
        ESP_LOGI(TAG, "Comando: %s", line);
        stream_trigger(&stream_window, quality); // a tarefa do stream responde e libera
        return;
    }

    camera_window_t window = {0, 0, CAMERA_SENSOR_WIDTH, CAMERA_SENSOR_HEIGHT, CALIB_FULL_WIDTH, CALIB_FULL_HEIGHT};
    int tof_samples = 1;
    if (!parse_capture(args, crop, &window, &tof_samples)) {
        ESP_LOGW(TAG, "Argumentos inválidos: %s", line);
        usb_link_send_error(kind, USB_STATUS_INVALID_ARG);
        capture_end();
        return;
    }

    ESP_LOGI(TAG, "Comando: %s", line);
    capture_trigger(&window, tof_samples); // a vTaskCapture responde e libera
}

static void vTaskUSB(void *pvParameters)
{
    char rx_buffer[320]; // CALIB_SET leva 236 caracteres de hex
    size_t rx_idx = 0;

    while (1) {
        uint8_t ch = 0;
        int bytes = usb_serial_jtag_read_bytes(&ch, 1, pdMS_TO_TICKS(50));
        if (bytes <= 0) {
            continue;
        }

        if (ch == '\n' || ch == '\r') {
            if (rx_idx > 0) {
                rx_buffer[rx_idx] = '\0';
                usb_handle_line(rx_buffer);
                rx_idx = 0;
            }
        } else if (rx_idx < sizeof(rx_buffer) - 1) {
            rx_buffer[rx_idx++] = (char)ch;
        } else {
            rx_idx = 0; // Descarta em caso de overflow
        }
    }
}

esp_err_t usb_link_task_init(void)
{
    xUsbTxMutex = xSemaphoreCreateMutex();
    if (!xUsbTxMutex) {
        return ESP_ERR_NO_MEM;
    }

    usb_serial_jtag_driver_config_t usb_config = {
        .tx_buffer_size = 8192,
        .rx_buffer_size = 1024,
    };

    esp_err_t ret = usb_serial_jtag_driver_install(&usb_config);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Falha driver USB: %s", esp_err_to_name(ret));
        return ret;
    }

    BaseType_t task_ret = xTaskCreatePinnedToCore(vTaskUSB, "vTaskUSB", 4096, NULL, 3, NULL, 0);

    return (task_ret == pdPASS) ? ESP_OK : ESP_FAIL;
}

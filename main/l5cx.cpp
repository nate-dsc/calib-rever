#include "l5cx.h"

#include <math.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "driver/i2c_master.h"
#include "driver/gpio.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "app_config.h"
#include "status_led.h"

extern "C" {
#include "vl53l5cx_api.h"
}

static const char *TAG = "L5CX";


typedef enum {
    L5CX_CMD_START,
    L5CX_CMD_STOP,
} l5cx_cmd_type_t;

typedef struct {
    l5cx_cmd_type_t type;
    uint32_t seq;
} l5cx_cmd_t;

typedef struct {
    uint32_t seq;
    esp_err_t err;
} l5cx_ack_t;

static QueueHandle_t xL5CXCmdQueue = NULL;
static QueueHandle_t xL5CXAckQueue = NULL;
static SemaphoreHandle_t xL5CXHistoryMutex = NULL;

static VL53L5CX_Configuration s_dev;
static VL53L5CX_ResultsData s_results;

static bool s_bus_ready = false;
static bool s_sensor_ready = false;
static bool s_ranging = false;
static uint32_t s_cmd_seq = 0;

static l5cx_frame_t s_history[L5CX_HISTORY];
static int s_history_count = 0;
static int s_history_next = 0;

static esp_err_t l5cx_bus_init(void)
{
    if (s_bus_ready) {
        return ESP_OK;
    }

    i2c_master_bus_config_t i2c_mst_config = {};
    i2c_mst_config.clk_source = I2C_CLK_SRC_DEFAULT;
    i2c_mst_config.i2c_port = I2C_NUM_0;
    i2c_mst_config.scl_io_num = (gpio_num_t)L5CX_PIN_SCL;
    i2c_mst_config.sda_io_num = (gpio_num_t)L5CX_PIN_SDA;
    i2c_mst_config.glitch_ignore_cnt = 7;
    i2c_mst_config.flags.enable_internal_pullup = true;

    i2c_master_bus_handle_t bus_handle;
    esp_err_t ret = i2c_new_master_bus(&i2c_mst_config, &bus_handle);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Falha barramento I2C: %s", esp_err_to_name(ret));
        return ret;
    }

    i2c_device_config_t dev_cfg = {};
    dev_cfg.dev_addr_length = I2C_ADDR_BIT_LEN_7;
    dev_cfg.device_address = VL53L5CX_DEFAULT_I2C_ADDRESS >> 1; // Endereço 7 bits (0x29)
    dev_cfg.scl_speed_hz = VL53L5CX_MAX_CLK_SPEED;              // 1 MHz

    s_dev.platform.bus_config = i2c_mst_config;
    ret = i2c_master_bus_add_device(bus_handle, &dev_cfg, &s_dev.platform.handle);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Falha sensor I2C: %s", esp_err_to_name(ret));
        i2c_del_master_bus(bus_handle);
        return ret;
    }

    s_dev.platform.reset_gpio = (gpio_num_t)L5CX_PIN_LPN;
    s_bus_ready = true;
    return ESP_OK;
}

/**
 * Reset físico, carga do firmware do ULD e configuração 8x8. Termina com o sensor em sleep.
 */
static esp_err_t l5cx_sensor_init(void)
{
    esp_err_t ret = l5cx_bus_init();
    if (ret != ESP_OK) {
        return ret;
    }

    VL53L5CX_Reset_Sensor(&s_dev.platform);

    uint8_t is_alive = 0;
    uint8_t status = vl53l5cx_is_alive(&s_dev, &is_alive);
    if (status != VL53L5CX_STATUS_OK || !is_alive) {
        ESP_LOGE(TAG, "Sensor nao detectado (status=%u)", status);
        return ESP_ERR_NOT_FOUND;
    }

    status = vl53l5cx_init(&s_dev);
    if (status != VL53L5CX_STATUS_OK) {
        ESP_LOGE(TAG, "Falha ULD (status=%u)", status);
        return ESP_FAIL;
    }

    // A resolução deve ser configurada antes dos outros parâmetros
    status = vl53l5cx_set_resolution(&s_dev, VL53L5CX_RESOLUTION_8X8);
    status |= vl53l5cx_set_ranging_frequency_hz(&s_dev, L5CX_RANGING_FREQ_HZ);
    status |= vl53l5cx_set_target_order(&s_dev, VL53L5CX_TARGET_ORDER_CLOSEST);
    status |= vl53l5cx_set_power_mode(&s_dev, VL53L5CX_POWER_MODE_SLEEP);
    if (status != VL53L5CX_STATUS_OK) {
        ESP_LOGE(TAG, "Falha na configuracao (status=%u)", status);
        return ESP_FAIL;
    }

    s_sensor_ready = true;
    s_ranging = false;
    ESP_LOGI(TAG, "Inicializado (8x8 @ %dHz), em sleep", L5CX_RANGING_FREQ_HZ);
    return ESP_OK;
}

static esp_err_t l5cx_do_start(void)
{
    if (s_ranging) {
        return ESP_OK;
    }

    if (!s_sensor_ready) {
        esp_err_t ret = l5cx_sensor_init();
        if (ret != ESP_OK) {
            return ret;
        }
    }

    uint8_t status = vl53l5cx_set_power_mode(&s_dev, VL53L5CX_POWER_MODE_WAKEUP);
    status |= vl53l5cx_start_ranging(&s_dev);
    if (status != VL53L5CX_STATUS_OK) {
        ESP_LOGE(TAG, "Falha ao iniciar ranging (status=%u)", status);
        s_sensor_ready = false; // força reset e nova inicialização na próxima tentativa
        return ESP_FAIL;
    }

    xSemaphoreTake(xL5CXHistoryMutex, portMAX_DELAY);
    s_history_count = 0;
    s_history_next = 0;
    xSemaphoreGive(xL5CXHistoryMutex);

    s_ranging = true;
    return ESP_OK;
}

static esp_err_t l5cx_do_stop(void)
{
    if (!s_ranging) {
        return ESP_OK;
    }
    s_ranging = false;

    uint8_t status = vl53l5cx_stop_ranging(&s_dev);
    status |= vl53l5cx_set_power_mode(&s_dev, VL53L5CX_POWER_MODE_SLEEP);
    if (status != VL53L5CX_STATUS_OK) {
        ESP_LOGE(TAG, "Falha ao entrar em sleep (status=%u)", status);
        s_sensor_ready = false;
        return ESP_FAIL;
    }
    return ESP_OK;
}

static void l5cx_store_results(int64_t timestamp_us)
{
    xSemaphoreTake(xL5CXHistoryMutex, portMAX_DELAY);

    l5cx_frame_t *frame = &s_history[s_history_next];
    frame->timestamp_us = timestamp_us;

    // Grade crua, na ordem do ULD (índice = r*8 + c): os flips são decididos no app de calibração
    for (int zone = 0; zone < TOF_ZONES; zone++) {
        int src = VL53L5CX_NB_TARGET_PER_ZONE * zone;
        frame->distance_mm[zone] = s_results.distance_mm[src];
        frame->target_status[zone] = s_results.target_status[src];
    }

    s_history_next = (s_history_next + 1) % L5CX_HISTORY;
    if (s_history_count < L5CX_HISTORY) {
        s_history_count++;
    }

    xSemaphoreGive(xL5CXHistoryMutex);
}

static void l5cx_poll(void)
{
    uint8_t is_ready = 0;
    uint8_t status = vl53l5cx_check_data_ready(&s_dev, &is_ready);
    if (status != VL53L5CX_STATUS_OK || !is_ready) {
        return;
    }

    int64_t timestamp_us = esp_timer_get_time();
    status = vl53l5cx_get_ranging_data(&s_dev, &s_results);
    if (status != VL53L5CX_STATUS_OK) {
        ESP_LOGE(TAG, "Erro ao obter ranging data (status=%u)", status);
        return;
    }

    l5cx_store_results(timestamp_us);
}

static void vTaskL5CX(void *pvParameters)
{
    // Inicializa já no boot (a carga do firmware do ULD é lenta); em falha, tenta de novo no l5cx_start
    if (l5cx_sensor_init() != ESP_OK) {
        status_led_set(LED_ERROR);
    }
    status_led_boot_done();

    while (1) {
        // Em sleep a tarefa só espera comandos; em ranging, consulta o sensor entre um comando e outro
        l5cx_cmd_t cmd;
        TickType_t wait = s_ranging ? pdMS_TO_TICKS(L5CX_POLL_MS) : portMAX_DELAY;

        if (xQueueReceive(xL5CXCmdQueue, &cmd, wait) == pdTRUE) {
            l5cx_ack_t ack = {};
            ack.seq = cmd.seq;
            ack.err = (cmd.type == L5CX_CMD_START) ? l5cx_do_start() : l5cx_do_stop();
            xQueueOverwrite(xL5CXAckQueue, &ack);
            continue;
        }

        l5cx_poll();
    }
}

static esp_err_t l5cx_send_command(l5cx_cmd_type_t type, uint32_t timeout_ms)
{
    l5cx_cmd_t cmd = {};
    cmd.type = type;
    cmd.seq = ++s_cmd_seq;

    if (xQueueSend(xL5CXCmdQueue, &cmd, pdMS_TO_TICKS(timeout_ms)) != pdTRUE) {
        return ESP_ERR_TIMEOUT;
    }

    int64_t deadline_us = esp_timer_get_time() + (int64_t)timeout_ms * 1000;
    while (1) {
        int64_t remaining_us = deadline_us - esp_timer_get_time();
        TickType_t wait = (remaining_us > 0) ? pdMS_TO_TICKS(remaining_us / 1000) : 0;

        l5cx_ack_t ack;
        if (xQueueReceive(xL5CXAckQueue, &ack, wait) != pdTRUE) {
            return ESP_ERR_TIMEOUT;
        }
        if (ack.seq == cmd.seq) {
            return ack.err;
        }
        // confirmação atrasada de um comando anterior: ignora
    }
}

esp_err_t l5cx_start(uint32_t timeout_ms)
{
    return l5cx_send_command(L5CX_CMD_START, timeout_ms);
}

esp_err_t l5cx_stop(uint32_t timeout_ms)
{
    return l5cx_send_command(L5CX_CMD_STOP, timeout_ms);
}

/**
 * Índices das count leituras do histórico mais próximas do instante, da mais próxima para a mais distante.
 * Chamar com o mutex do histórico.
 */
static int l5cx_nearest_indices(int64_t timestamp_us, int count, int *indices)
{
    int64_t diffs[L5CX_HISTORY];
    int used = 0;
    for (int i = 0; i < s_history_count; i++) {
        int64_t diff = s_history[i].timestamp_us - timestamp_us;
        diff = (diff < 0) ? -diff : diff;
        // Inserção ordenada, mantendo só as count primeiras
        int pos = (used < count) ? used : count;
        while (pos > 0 && diffs[pos - 1] > diff) {
            if (pos < count) {
                diffs[pos] = diffs[pos - 1];
                indices[pos] = indices[pos - 1];
            }
            pos--;
        }
        if (pos < count) {
            diffs[pos] = diff;
            indices[pos] = i;
            if (used < count) {
                used++;
            }
        }
    }
    return used;
}

static void sort_i16(int16_t *values, int count)
{
    for (int i = 1; i < count; i++) {
        int16_t v = values[i];
        int j = i;
        while (j > 0 && values[j - 1] > v) {
            values[j] = values[j - 1];
            j--;
        }
        values[j] = v;
    }
}

/**
 * Combina as leituras escolhidas zona a zona. Com uma leitura só, copia a leitura crua.
 * Chamar com o mutex do histórico.
 */
static void l5cx_combine(const int *indices, int count, l5cx_result_t *out)
{
    const l5cx_frame_t *nearest = &s_history[indices[0]];
    out->timestamp_us = nearest->timestamp_us;
    out->samples = count;

    for (int zone = 0; zone < TOF_ZONES; zone++) {
        int16_t valid[L5CX_HISTORY];
        int n_valid = 0;
        for (int k = 0; k < count; k++) {
            const l5cx_frame_t *frame = &s_history[indices[k]];
            uint8_t status = frame->target_status[zone];
            if (status == L5CX_STATUS_VALID_A || status == L5CX_STATUS_VALID_B) {
                valid[n_valid++] = frame->distance_mm[zone];
            }
        }
        out->n_valid[zone] = (uint8_t)n_valid;

        if (count == 1) {
            out->distance_mm[zone] = nearest->distance_mm[zone];
            out->target_status[zone] = nearest->target_status[zone];
            out->std_01mm[zone] = 0;
            continue;
        }

        if (n_valid == 0) {
            out->distance_mm[zone] = nearest->distance_mm[zone];
            out->target_status[zone] = L5CX_STATUS_INVALID;
            out->std_01mm[zone] = 0;
            continue;
        }

        sort_i16(valid, n_valid);
        int median = (n_valid % 2) ? valid[n_valid / 2] : (valid[n_valid / 2 - 1] + valid[n_valid / 2] + 1) / 2;
        float mean = 0.0f;
        for (int k = 0; k < n_valid; k++) {
            mean += valid[k];
        }
        mean /= n_valid;
        float var = 0.0f;
        for (int k = 0; k < n_valid; k++) {
            var += (valid[k] - mean) * (valid[k] - mean);
        }
        float std_mm = (n_valid > 1) ? sqrtf(var / (n_valid - 1)) : 0.0f;
        float std_01mm = std_mm * 10.0f + 0.5f;

        out->distance_mm[zone] = (int16_t)median;
        out->target_status[zone] = (2 * n_valid >= count) ? L5CX_STATUS_VALID_A : L5CX_STATUS_INVALID;
        out->std_01mm[zone] = (std_01mm > 65535.0f) ? 65535 : (uint16_t)std_01mm;
    }
}

esp_err_t l5cx_get_samples(int64_t timestamp_us, int samples, uint32_t timeout_ms, l5cx_result_t *out)
{
    if (samples < 1) {
        samples = 1;
    } else if (samples > L5CX_HISTORY) {
        samples = L5CX_HISTORY;
    }
    int64_t deadline_us = esp_timer_get_time() + (int64_t)timeout_ms * 1000;

    while (1) {
        int indices[L5CX_HISTORY];
        bool has_later = false;
        bool done = false;
        bool timed_out = esp_timer_get_time() >= deadline_us;

        xSemaphoreTake(xL5CXHistoryMutex, portMAX_DELAY);
        for (int i = 0; i < s_history_count; i++) {
            if (s_history[i].timestamp_us >= timestamp_us) {
                has_later = true;
            }
        }
        // Espera uma leitura posterior ao quadro (a mais próxima pode ser ela) e leituras suficientes;
        // no timeout, usa o que houver
        int available = (s_history_count < samples) ? s_history_count : samples;
        if (available > 0 && ((has_later && s_history_count >= samples) || timed_out)) {
            int used = l5cx_nearest_indices(timestamp_us, available, indices);
            l5cx_combine(indices, used, out);
            done = true;
        }
        xSemaphoreGive(xL5CXHistoryMutex);

        if (done) {
            if (out->samples < samples) {
                ESP_LOGW(TAG, "Só %d de %d leituras disponíveis", out->samples, samples);
            }
            return ESP_OK;
        }
        if (timed_out) {
            return ESP_ERR_TIMEOUT;
        }
        vTaskDelay(pdMS_TO_TICKS(L5CX_POLL_MS));
    }
}

esp_err_t l5cx_task_init(void)
{
    xL5CXCmdQueue = xQueueCreate(2, sizeof(l5cx_cmd_t));
    xL5CXAckQueue = xQueueCreate(1, sizeof(l5cx_ack_t));
    xL5CXHistoryMutex = xSemaphoreCreateMutex();
    if (!xL5CXCmdQueue || !xL5CXAckQueue || !xL5CXHistoryMutex) {
        ESP_LOGE(TAG, "Não foi possível criar as filas do L5CX");
        return ESP_ERR_NO_MEM;
    }

    BaseType_t ret = xTaskCreatePinnedToCore(vTaskL5CX, "vTaskL5CX", 8192, NULL, 2, NULL, 1);

    return (ret == pdPASS) ? ESP_OK : ESP_FAIL;
}

esp_err_t l5cx_get_latest(int64_t after_us, l5cx_frame_t *out)
{
    esp_err_t ret = ESP_ERR_NOT_FOUND;

    xSemaphoreTake(xL5CXHistoryMutex, portMAX_DELAY);
    if (s_history_count > 0) {
        const l5cx_frame_t *latest = &s_history[(s_history_next + L5CX_HISTORY - 1) % L5CX_HISTORY];
        if (latest->timestamp_us > after_us) {
            *out = *latest;
            ret = ESP_OK;
        }
    }
    xSemaphoreGive(xL5CXHistoryMutex);

    return ret;
}

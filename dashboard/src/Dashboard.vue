<script setup>
import { invoke, isTauri } from '@tauri-apps/api/core'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { AudioLines, Grip, Pause, Play, X } from 'lucide-vue-next'
import { computed, onMounted, onUnmounted, ref } from 'vue'

const native = isTauri()
const snapshot = ref({ state: native ? 'starting' : 'browser' })
const busy = ref(false)
const api_ready = ref(false)
let timer
let reading = false

const status_text = computed(() => ({
  starting: '正在连接',
  listening: '监听中',
  silence: '音量过低',
  unknown: '待确认',
  detected: '已识别',
  paused: '已暂停',
  error: '连接异常',
  browser: api_ready.value ? 'API 已连接' : 'Web 预览',
}[snapshot.value.state] || '监听中'))

const headline = computed(() => {
  const result = snapshot.value
  if (result.state === 'detected') return result.speaker_name || result.speaker_en
  return {
    starting: '正在启动识别',
    listening: '等待系统播放',
    silence: '静音或音量过低',
    unknown: '说话人待确认',
    paused: '已暂停识别',
    error: '识别暂不可用',
    browser: '系统声音识别',
  }[result.state]
})

const detail = computed(() => {
  const result = snapshot.value
  if (result.state === 'error') return result.detail || '请检查本地模型服务'
  if (result.state === 'detected' && result.speaker_name) return result.speaker_en
  if (result.state === 'browser') return '在桌面悬浮窗中读取系统播放音频'
  if (result.state === 'silence') return '已收到音频帧，音量低于识别门槛'
  if (result.state === 'paused') return '点击继续识别'
  return '默认播放设备'
})

const confidence = computed(() => snapshot.value.confidence == null
  ? '—'
  : `${(snapshot.value.confidence * 100).toFixed(1)}%`)

async function refresh() {
  if (busy.value || reading) return
  reading = true
  try {
    const next = await invoke('capture_snapshot')
    if (!busy.value) snapshot.value = next
  } catch {
    snapshot.value = { state: 'error', detail: '无法连接桌面采集模块' }
  } finally {
    reading = false
  }
}

async function toggle() {
  busy.value = true
  try {
    snapshot.value = await invoke('set_capture_active', { active: snapshot.value.state === 'paused' })
  } catch {
    snapshot.value = { state: 'error', detail: '无法切换采集状态' }
  } finally {
    busy.value = false
  }
}

async function check_api() {
  try {
    const response = await fetch('/api/speaker/live/settings')
    api_ready.value = response.ok
  } catch {
    api_ready.value = false
  }
}

onMounted(() => {
  if (native) {
    refresh()
    timer = window.setInterval(refresh, 250)
  } else {
    check_api()
  }
})
onUnmounted(() => window.clearInterval(timer))
</script>

<template>
  <main class="surface" :class="{ desktop: native }">
    <article class="overlay">
      <header class="top_row" :data-tauri-drag-region="native ? '' : undefined">
        <AudioLines :size="18" class="brand_icon" />
        <h1>剧情声纹</h1>
        <span class="status" :class="snapshot.state" aria-live="polite">
          <i />{{ status_text }}
        </span>
        <div v-if="native" class="controls">
          <button type="button" :title="snapshot.state === 'paused' ? '继续识别' : '暂停识别'"
            :aria-label="snapshot.state === 'paused' ? '继续识别' : '暂停识别'" :disabled="busy" @click="toggle">
            <Play v-if="snapshot.state === 'paused'" :size="15" />
            <Pause v-else :size="15" />
          </button>
          <button type="button" title="关闭悬浮窗" aria-label="关闭悬浮窗" @click="getCurrentWindow().close()"><X :size="17" /></button>
        </div>
      </header>

      <section class="reading" aria-label="当前说话人" aria-live="polite">
        <div class="identity">
          <span class="field">{{ native ? '当前说话人' : '实时识别 API' }}</span>
          <strong>{{ headline }}</strong>
          <small>{{ detail }}</small>
        </div>
        <div v-if="native" class="score" :title="snapshot.model_run || '模型最高类别分数'">
          <span class="field">置信度</span>
          <strong :class="{ empty: confidence === '—' }">{{ confidence }}</strong>
        </div>
        <a v-else href="/docs" class="api_link">API 文档</a>
      </section>
      <footer v-if="native" class="drag_handle" data-tauri-drag-region aria-hidden="true"><Grip :size="14" /></footer>
    </article>
  </main>
</template>

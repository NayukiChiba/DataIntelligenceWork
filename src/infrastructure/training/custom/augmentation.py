"""为自研模型构造覆盖不同语音时长的训练输入。"""

from random import Random

from src.infrastructure.training.shared.device import AudioWindow


def shorten_training_window(
    window: AudioWindow,
    random: Random,
    probability: float,
    minimum: int,
    maximum: int,
) -> AudioWindow:
    """从长语音截取有声短片段，保持模型输入的填充长度。

    Args:
        window: 原始波形和有效采样点数，命中增强时原地替换波形。
        random: 本轮训练使用的可复现随机源。
        probability: 对超过最大长度的窗口尝试截短的概率。
        minimum: 截短窗口的最小采样点数。
        maximum: 截短窗口的最大采样点数。
    Returns:
        补齐后的波形和截短后的有效采样点数。
    """
    audio, length = window
    if probability == 0 or length <= maximum or random.random() >= probability:
        return window
    size = random.randint(minimum, maximum)
    offset = random.randrange(length - size + 1)
    segment = audio[offset : offset + size]
    # 跳过以停顿为主的切片，避免对近静音输入强行附上角色标签。
    if segment.square().mean() < audio[:length].square().mean() / 4:
        return window
    segment = segment.clone()
    audio.zero_()
    audio[:size] = segment
    return audio, size

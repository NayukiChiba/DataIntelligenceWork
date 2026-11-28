"""从终端浏览和整理语音数据。"""

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.message import Message
from textual.widgets import Button, DataTable, Footer, Header, Input, Static

from configs.configs import PATHS
from src.api import (
    CollectionBusy,
    VoiceRecord,
    VoiceService,
    VoiceSourceError,
    create_voice_service,
)

PAGE_SIZE = 40


class CollectionFinished(Message):
    """后台整理任务完成时向终端界面发送的消息。

    Attributes:
        status: 可直接显示的整理结果或错误说明。
    """

    def __init__(self, status: str) -> None:
        """创建携带整理结果的消息。

        Args:
            status: 整理任务结束后显示给用户的状态文本。
        """
        super().__init__()
        self.status = status


class VoiceTui(App[None]):
    """用于浏览和整理角色语音标注的终端界面。

    Attributes:
        TITLE: 显示在终端标题栏中的应用名称。
        BINDINGS: 刷新页面和退出界面的快捷键绑定。
        CSS: 筛选区、表格和台词详情的布局样式。
        service: 用于查询标注及整理本地数据的语音服务。
        offset: 当前页首条标注的偏移量。
        records: 当前页语音 ID 到标注记录的映射。
    """

    TITLE = "原神中文语音"
    BINDINGS = [("f5", "refresh", "刷新"), ("q", "quit", "退出")]
    CSS = """
    #coverage, #status { height: 1; padding: 0 1; }
    #filters, #navigation { height: 3; padding: 0 1; }
    #filters Input { width: 1fr; margin-right: 1; }
    #records { height: 2fr; margin: 0 1; }
    #details { height: 1fr; min-height: 4; margin: 0 1; border: round $surface-lighten-2; padding: 0 1; }
    #position { width: 1fr; height: 3; content-align: center middle; }
    """

    def __init__(self, service: VoiceService) -> None:
        """初始化终端应用和分页状态。

        Args:
            service: 提供查询、覆盖报告和本地整理功能的语音服务。
        """
        super().__init__()
        self.service = service
        self.offset = 0
        self.records: dict[str, VoiceRecord] = {}

    def compose(self) -> ComposeResult:
        """组装筛选、列表、台词和采集控件。

        Yields:
            按显示顺序排列的 Textual 控件。
        """
        yield Header()
        yield Static(id="coverage", markup=False)
        with Horizontal(id="filters"):
            yield Input(placeholder="角色，例如旅行者", id="character")
            yield Input(placeholder="说话人，例如派蒙", id="speaker")
            yield Button("查询", id="search", variant="primary")
        yield DataTable(id="records", cursor_type="row", zebra_stripes=True)
        with VerticalScroll(id="details"):
            yield Static("选中一条记录查看台词", id="transcript", markup=False)
        with Horizontal(id="navigation"):
            yield Button("上一页", id="previous")
            yield Button("下一页", id="next")
            yield Static(id="position", markup=False)
            yield Button("整理本地标注", id="collect")
        yield Static(id="status", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        """初始化表格并显示本地数据。"""
        table = self.query_one(DataTable)
        table.add_column("角色", width=14)
        table.add_column("说话人", width=19)
        table.add_column("场景", width=17)
        table.add_column("语音标题", width=34)
        self.action_refresh()
        table.focus()

    def action_refresh(self) -> None:
        """重新读取本地标注和覆盖报告。"""
        self.offset = 0
        try:
            report = self.service.get_coverage()
            pages = report["pagesByStatus"]
            coverage = (
                f"标注 {report['annotationRows']}  ·  音频 {report['downloadedFiles']}"
                f"  ·  缺失页面 {pages.get('unavailable', 0)}"
            )
        except FileNotFoundError:
            coverage = "暂无采集报告"
        except (OSError, ValueError) as error:
            coverage = f"读取采集报告失败：{error}"
        self.query_one("#coverage", Static).update(coverage)
        self.show_page()

    def show_page(self) -> None:
        """查询所选数据页并刷新台词详情。"""
        character = self.query_one("#character", Input).value.strip() or None
        speaker = self.query_one("#speaker", Input).value.strip() or None
        table = self.query_one(DataTable)
        table.clear()
        self.records.clear()
        details = self.query_one("#transcript", Static)
        try:
            page = self.service.list_voices(
                character=character,
                speaker=speaker,
                offset=self.offset,
                limit=PAGE_SIZE,
            )
            items, total = page["items"], page["total"]
            details.update("选中一条记录查看台词" if items else "没有匹配的标注")
        except FileNotFoundError:
            items, total = [], 0
            details.update("暂无语音标注，可使用「整理本地标注」导入观测枢词条 JSON")
        except (OSError, ValueError) as error:
            items, total = [], 0
            details.update(f"读取语音标注失败：{error}")
        for row in items:
            self.records[row["id"]] = row
            table.add_row(
                Text(row["character"]),
                Text("、".join(row["speakers"]) or "待标注"),
                Text(row["scene"]),
                Text(row["topic"]),
                key=row["id"],
            )
        if items:
            self.show_transcript(items[0])
        position = (
            f"{self.offset + 1}–{self.offset + len(items)} / {total}"
            if items
            else f"共 {total} 条"
        )
        self.query_one("#position", Static).update(position)
        self.query_one("#previous", Button).disabled = self.offset == 0
        self.query_one("#next", Button).disabled = (
            self.offset + len(items) >= total or not items
        )

    @on(Button.Pressed, "#search")
    @on(Input.Submitted)
    def search_voices(self) -> None:
        """使用筛选条件，从第一页开始查询。"""
        self.offset = 0
        self.show_page()

    @on(Button.Pressed, "#previous")
    def show_previous(self) -> None:
        """显示上一页标注。"""
        self.offset = max(0, self.offset - PAGE_SIZE)
        self.show_page()

    @on(Button.Pressed, "#next")
    def show_next(self) -> None:
        """显示下一页标注。"""
        self.offset += PAGE_SIZE
        self.show_page()

    @on(DataTable.RowHighlighted)
    def highlight_record(self, event: DataTable.RowHighlighted) -> None:
        """在高亮记录变化时展示对应台词。

        Args:
            event: 包含新高亮行标注 ID 的表格事件。
        """
        if row := self.records.get(event.row_key.value):
            self.show_transcript(row)

    def show_transcript(self, row: VoiceRecord) -> None:
        """展示语音标题、音频路径和台词。

        Args:
            row: 要显示在详情区域的语音标注记录。
        """
        audio = row["audioPath"] or "暂无本地音频"
        text = row["transcript"] or "暂无台词"
        self.query_one("#transcript", Static).update(
            f"{row['topic']}  ·  {audio}\n{text}"
        )
        self.query_one("#details", VerticalScroll).scroll_home(animate=False)

    @on(Button.Pressed, "#collect")
    def start_collection(self) -> None:
        """开始整理本地标注，保持终端界面可操作。"""
        self.query_one("#collect", Button).disabled = True
        self.query_one("#status", Static).update("正在整理本地标注…")
        self.collect_local_voices()

    @work(thread=True)
    def collect_local_voices(self) -> None:
        """在后台读取已保存的页面和音频，更新数据清单。"""
        try:
            result = self.service.collect(
                offline_pages=True,
                metadata_only=True,
                saved_dir=PATHS.saved_wiki_pages_dir,
                notify=lambda _: None,
            )
            missing = result.coverage["pagesByStatus"].get("unavailable", 0)
            status = f"整理完成，缺失页面 {missing} 个" if missing else "整理完成"
        except (CollectionBusy, VoiceSourceError, OSError, ValueError) as error:
            status = f"整理失败：{error}"
        self.post_message(CollectionFinished(status))

    @on(CollectionFinished)
    def finish_collection(self, event: CollectionFinished) -> None:
        """在后台整理结束后恢复按钮并刷新列表。

        Args:
            event: 携带后台整理结果或错误说明的消息。
        """
        self.query_one("#collect", Button).disabled = False
        self.action_refresh()
        self.query_one("#status", Static).update(event.status)


def run_tui() -> None:
    """启动终端语音界面。"""
    VoiceTui(create_voice_service()).run()

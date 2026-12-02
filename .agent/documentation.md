# 文档与代码注释

## 项目文档

- 在项目约定的位置记录安装、构建、启动、运行配置和公开接口。需要特定工具、工作目录、权限或环境变量时，将其写在对应步骤中。
- 启动说明至少包含适用的入口和使用方式。配置说明应标明参数含义、适用条件和默认值。接口示例应与实际参数、输入输出和错误行为一致。
- 修改可见行为时，同步更新帮助文本、使用文档及相关示例。重复出现的详细说明由一处维护，其他位置链接到该说明。

## 公开成员说明

- 类、类型、公开函数和方法的说明先概括用途，再根据适用情况记录参数、公开属性、返回值、迭代产出和调用方需要处理的错误。
- 参数和属性说明写出名称、用途及必要的约束。存在默认值、单位、取值范围或可空条件时，说明其对调用方式的影响。
- 文档字符串沿用项目约定的语言、格式和缩进。使用分节格式时，按其约定组织参数、属性、返回值、迭代产出和异常。名称、类型和默认值与代码签名保持一致。

## 代码注释

- 注释用于记录代码本身难以表达的设计原因、兼容性约束或边界条件。
- 变更实现时一并检查相关注释，确保其中的前提和限制仍然成立。

## Python 文档字符串

- 每个类使用 Google 风格的中文文档字符串。首行概括实例的用途，有公开属性时在 `Attributes:` 中逐项说明，数据类和请求模型的字段也适用。[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html#s3.8-comments-and-docstrings)
- 显式构造方法和带参数的公开方法用 `Args:` 说明参数。用 `Returns:`、`Yields:` 和 `Raises:` 说明适用的返回值、迭代结果和调用方需要处理的异常。各小节下缩进四个空格，并沿用签名中的类型提示。

## Google 风格的具体写法

- 文档字符串使用三双引号，第一行用完整句子概括用途，控制在 80 个字符内。需要补充说明时，摘要后空一行，再写正文或分节。一个模块内保持摘要句式一致。
- 模块开头说明模块职责、公开入口和典型用法。公开接口、逻辑复杂或行为不直观的函数都应提供文档字符串。调用方应能据此判断怎么调用，以及会遇到哪些结果和副作用。
- 参数说明集中写在 `Args:`，公开属性写在 `Attributes:`。写明调用方需要知道的单位、有效范围、默认值、空值含义和是否会修改入参。类型提示已经表达清楚的类型可以直接引用签名。
- 普通返回值用 `Returns:`，生成器逐次产出的值用 `Yields:`。仅用于执行动作且没有有意义返回值的函数可以省略 `Returns:`。在 `Raises:` 中说明调用方需要处理的异常及其触发条件。
- 复杂操作前使用块注释说明原因、顺序约束或兼容要求。局部语句的隐含行为可使用行尾注释。注释应帮助读者理解代码中难以看出的信息，例如数据来源、边界条件、并发假设和失败后如何恢复。[Google Python Style Guide §3.8](https://google.github.io/styleguide/pyguide.html#s3.8-comments-and-docstrings)

### 类、方法和生成器示例

```python
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class RecordPage:
    """保存同一批次的记录编号。

    Attributes:
        record_ids: 按读取顺序排列的编号，空元组表示本批次没有记录。
    """

    record_ids: tuple[str, ...]

    def first_record_id(self, *, prefix: str) -> str:
        """返回第一个匹配前缀的编号。

        Args:
            prefix: 编号前缀。传入空字符串时匹配所有编号。

        Returns:
            按读取顺序出现的第一个匹配编号。

        Raises:
            LookupError: 本批次没有匹配的编号时。
        """
        for record_id in self.record_ids:
            if record_id.startswith(prefix):
                return record_id
        raise LookupError(prefix)


def iter_record_ids(page: RecordPage) -> Iterator[str]:
    """按读取顺序逐个产出本批次的记录编号。

    Args:
        page: 从存储层读取的一批记录编号。

    Yields:
        当前记录的编号。空批次不产生任何值。
    """
    yield from page.record_ids
```

### 注释示例

```python
# 旧版导出文件可能重复记录同一编号，保留首次出现顺序以兼容下游分页。
unique_record_ids = tuple(dict.fromkeys(record_ids))
```

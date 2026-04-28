import glob
import json
import zipfile


def _load_xmind_content():
    files = glob.glob("*.xmind")
    assert files, "xmind file not found"
    with zipfile.ZipFile(files[0], "r") as zf:
        return json.loads(zf.read("content.json").decode("utf-8"))


def _collect_titles(topic, out):
    title = topic.get("title")
    if title:
        out.append(title)
    children = topic.get("children", {})
    for key in ("attached", "detached"):
        for c in children.get(key, []) or []:
            _collect_titles(c, out)


def test_ch10_high_value_points_exist_in_xmind():
    content = _load_xmind_content()
    root = content[0]["rootTopic"]
    titles = []
    _collect_titles(root, titles)

    expected = [
        "P0：人脸识别登录主链路",
        "P0：商品购买与库存扣减",
        "P0：AI接口异常处理",
        "P0：管理员身份与权限风险",
    ]
    for item in expected:
        assert item in titles


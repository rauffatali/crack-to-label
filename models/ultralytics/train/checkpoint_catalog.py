"""Official Ultralytics release-asset pins for the 30 Trainer targets."""

from dataclasses import dataclass
from types import MappingProxyType


CATALOG_VERSION = 1
RELEASE = "v8.4.0"
RELEASE_URL = "https://github.com/ultralytics/assets/releases/tag/" + RELEASE


@dataclass(frozen=True, slots=True)
class CheckpointAsset:
    asset_id: int
    byte_count: int
    sha256: str


# GitHub release-asset IDs, sizes, and server-published SHA-256 values.
CHECKPOINTS = MappingProxyType({
    "yolo11l-seg.pt": CheckpointAsset(340060319, 56096965, "cabe90049795dfc9a370b7934d6dec7f6b9e44a20e573b0ff81b7e205512c872"),
    "yolo11l.pt": CheckpointAsset(340060457, 51387343, "9ebd0e09d59811db4b1d61e2bc6730649608b1ac47f8dd01e2da6bca7c20023f"),
    "yolo11m-seg.pt": CheckpointAsset(340060476, 45400152, "eb9a06f63e2206c35d68d839b08c362429ebecf933ad54c1ad68b2fd001c17cf"),
    "yolo11m.pt": CheckpointAsset(340060546, 40684120, "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95"),
    "yolo11n-seg.pt": CheckpointAsset(340060952, 6182636, "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152"),
    "yolo11n.pt": CheckpointAsset(340060970, 5613764, "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
    "yolo11s-seg.pt": CheckpointAsset(340060725, 20669228, "1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3"),
    "yolo11s.pt": CheckpointAsset(340060754, 19313732, "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"),
    "yolo11x-seg.pt": CheckpointAsset(340059488, 125090821, "4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c"),
    "yolo11x.pt": CheckpointAsset(340059659, 114636239, "7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24"),
    "yolo26l-seg.pt": CheckpointAsset(340096303, 63700037, "636024306410afa1732692322fba57d22ea2b1c2f07613fcee131a93d7dd380c"),
    "yolo26l.pt": CheckpointAsset(340096027, 53211173, "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26"),
    "yolo26m-seg.pt": CheckpointAsset(340096318, 54750385, "16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5"),
    "yolo26m.pt": CheckpointAsset(340096038, 44255705, "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7"),
    "yolo26n-seg.pt": CheckpointAsset(340096328, 6719965, "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f"),
    "yolo26n.pt": CheckpointAsset(340096055, 5544453, "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"),
    "yolo26s-seg.pt": CheckpointAsset(340096333, 23467933, "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4"),
    "yolo26s.pt": CheckpointAsset(340096060, 20422725, "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b"),
    "yolo26x-seg.pt": CheckpointAsset(340096339, 142129861, "92b3de0065766a17180d6219858717dc9d03cdce8a3ca9576c97fd75aabb64f3"),
    "yolo26x.pt": CheckpointAsset(340096067, 118667365, "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92"),
    "yolov8l-seg.pt": CheckpointAsset(340059841, 92417004, "ca3ec94c445aeaf79c2b57982fb451060f18a7561e2c20b4d26bb9dc1fcabf93"),
    "yolov8l.pt": CheckpointAsset(340059985, 87792836, "64c9115303f6a25575f82200d1b22ec409fa6bd7d08d0313884fc20d919478cd"),
    "yolov8m-seg.pt": CheckpointAsset(340060333, 54921020, "51fa7e5ef385efa6d5b1d8e31b73399be6ed5d7ca71bda4bd4b2794bb445c4f4"),
    "yolov8m.pt": CheckpointAsset(340060435, 52136884, "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"),
    "yolov8n-seg.pt": CheckpointAsset(340060887, 7071756, "a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c"),
    "yolov8n.pt": CheckpointAsset(340060940, 6549796, "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"),
    "yolov8s-seg.pt": CheckpointAsset(340060665, 23914764, "0bac0770b55e5eb5b76a61bc535673288dcec36c2bc0cd25ee0d584c632f3413"),
    "yolov8s.pt": CheckpointAsset(340060713, 22588772, "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"),
    "yolov8x-seg.pt": CheckpointAsset(340572537, 144101612, "c333d6a7aff884ec821050eacdab29871f3edd10d996cf48746a02f8e01f1b5d"),
    "yolov8x.pt": CheckpointAsset(340572624, 136890692, "3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8"),
})
MAX_CHECKPOINT_BYTES = max(asset.byte_count for asset in CHECKPOINTS.values())


def matches(name, byte_count, sha256):
    asset = CHECKPOINTS.get(name)
    return asset is not None and (asset.byte_count, asset.sha256) == (byte_count, sha256)

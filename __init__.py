from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .nodes import VideoChat3Understand


class VideoChat3Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [VideoChat3Understand]


async def comfy_entrypoint() -> VideoChat3Extension:
    return VideoChat3Extension()


__all__ = ["comfy_entrypoint"]

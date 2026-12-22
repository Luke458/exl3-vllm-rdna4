# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM main's Muse Glimmer tool parser at db427dc2d0 (#75696: text in the commentary channel is content)."""

from vllm.tool_parsers.muse_tool_parser import MuseToolParser


class MuseGlimmerToolParser(MuseToolParser):
    _preserve_string_parameters = False
    _reasoning_recipients = ("self",)
    _content_recipients = (None, "user", "commentary")
    _non_tool_recipients = ("self", "user", "commentary")

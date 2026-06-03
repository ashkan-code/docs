#!/usr/bin/env python3
"""
Wan Video Generation MCP Server via Replicate API
Supports: wan-2.1 text-to-video and image-to-video
"""

import os
import time
import asyncio
from typing import Optional
import replicate
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

server = Server("wan-video")

WAN_MODELS = {
    "wan2.1-t2v-720p": "wavespeed-ai/wan2.1-t2v-720p",
    "wan2.1-t2v-480p": "wavespeed-ai/wan2.1-t2v-480p",
    "wan2.1-i2v-720p": "wavespeed-ai/wan2.1-i2v-720p-img2vid",
    "wan2.1-i2v-480p": "wavespeed-ai/wan2.1-i2v-480p-img2vid",
}


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="generate_video",
            description=(
                "Generate a video using Wan2.1 via Replicate. "
                "Supports text-to-video (t2v) and image-to-video (i2v). "
                "For i2v, provide image_url as a reference frame."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Text description of the video to generate.",
                    },
                    "model": {
                        "type": "string",
                        "enum": list(WAN_MODELS.keys()),
                        "default": "wan2.1-t2v-720p",
                        "description": "Wan model variant to use.",
                    },
                    "image_url": {
                        "type": "string",
                        "description": "URL of a reference image (required for i2v models).",
                    },
                    "num_frames": {
                        "type": "integer",
                        "default": 81,
                        "description": "Number of frames (16 = ~1s at 16fps). Common: 81 (~5s).",
                    },
                    "fps": {
                        "type": "integer",
                        "default": 16,
                        "description": "Frames per second.",
                    },
                    "guidance_scale": {
                        "type": "number",
                        "default": 7.0,
                        "description": "How closely to follow the prompt (1-20).",
                    },
                    "negative_prompt": {
                        "type": "string",
                        "default": "blurry, low quality, distorted, ugly",
                        "description": "What to avoid in the video.",
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Random seed for reproducibility.",
                    },
                },
                "required": ["prompt"],
            },
        ),
        types.Tool(
            name="list_models",
            description="List available Wan video models.",
            inputSchema={"type": "object", "properties": {}},
        ),
        types.Tool(
            name="check_status",
            description="Check the status of a Replicate prediction by ID.",
            inputSchema={
                "type": "object",
                "properties": {
                    "prediction_id": {
                        "type": "string",
                        "description": "Replicate prediction ID returned by generate_video.",
                    }
                },
                "required": ["prediction_id"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    api_token = os.environ.get("REPLICATE_API_TOKEN")
    if not api_token:
        return [types.TextContent(
            type="text",
            text="Error: REPLICATE_API_TOKEN environment variable is not set. "
                 "Get your token from https://replicate.com/account/api-tokens",
        )]

    client = replicate.Client(api_token=api_token)

    if name == "list_models":
        lines = ["Available Wan models:\n"]
        for key, full_name in WAN_MODELS.items():
            kind = "image-to-video" if "i2v" in key else "text-to-video"
            res = "720p" if "720p" in key else "480p"
            lines.append(f"- **{key}** ({kind}, {res}) → {full_name}")
        return [types.TextContent(type="text", text="\n".join(lines))]

    if name == "check_status":
        pred_id = arguments["prediction_id"]
        try:
            prediction = client.predictions.get(pred_id)
            status = prediction.status
            output = prediction.output
            error = prediction.error
            msg = f"Prediction `{pred_id}`\nStatus: **{status}**\n"
            if output:
                if isinstance(output, list):
                    msg += f"Output URL(s):\n" + "\n".join(f"- {u}" for u in output)
                else:
                    msg += f"Output: {output}"
            if error:
                msg += f"\nError: {error}"
            return [types.TextContent(type="text", text=msg)]
        except Exception as e:
            return [types.TextContent(type="text", text=f"Error checking status: {e}")]

    if name == "generate_video":
        prompt = arguments["prompt"]
        model_key = arguments.get("model", "wan2.1-t2v-720p")
        image_url = arguments.get("image_url")
        num_frames = arguments.get("num_frames", 81)
        fps = arguments.get("fps", 16)
        guidance_scale = arguments.get("guidance_scale", 7.0)
        negative_prompt = arguments.get("negative_prompt", "blurry, low quality, distorted, ugly")
        seed = arguments.get("seed")

        if model_key not in WAN_MODELS:
            return [types.TextContent(
                type="text",
                text=f"Unknown model '{model_key}'. Available: {list(WAN_MODELS.keys())}",
            )]

        is_i2v = "i2v" in model_key
        if is_i2v and not image_url:
            return [types.TextContent(
                type="text",
                text=f"Model '{model_key}' is image-to-video and requires 'image_url'.",
            )]

        model_path = WAN_MODELS[model_key]
        input_data = {
            "prompt": prompt,
            "num_frames": num_frames,
            "fps": fps,
            "guidance_scale": guidance_scale,
            "negative_prompt": negative_prompt,
        }
        if seed is not None:
            input_data["seed"] = seed
        if is_i2v:
            input_data["image"] = image_url

        try:
            prediction = client.predictions.create(
                model=model_path,
                input=input_data,
            )
            pred_id = prediction.id
            result = (
                f"Video generation started!\n\n"
                f"**Prediction ID:** `{pred_id}`\n"
                f"**Model:** {model_key}\n"
                f"**Status:** {prediction.status}\n\n"
                f"Use `check_status` with id `{pred_id}` to poll for the result.\n"
                f"Or view it at: https://replicate.com/p/{pred_id}"
            )
            return [types.TextContent(type="text", text=result)]
        except replicate.exceptions.ReplicateError as e:
            return [types.TextContent(type="text", text=f"Replicate API error: {e}")]
        except Exception as e:
            return [types.TextContent(type="text", text=f"Unexpected error: {e}")]

    return [types.TextContent(type="text", text=f"Unknown tool: {name}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())

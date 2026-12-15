import asyncio

from zhivex_ai import GatewayConfig, GatewayMessage, GatewayModelTarget, create_anthropic, create_gateway, create_openai


async def main() -> None:
    gateway = create_gateway(
        GatewayConfig(
            stream_buffer_size=4096,
            adapters={
                "openai": create_openai(),
                "anthropic": create_anthropic(),
            }
        )
    )
    async with gateway.stream_text(
        messages=[GatewayMessage(role="user", content="Say hello in one short sentence.")],
        primary=GatewayModelTarget(provider="openai", model_id="gpt-5.6-terra"),
        fallbacks=[GatewayModelTarget(provider="anthropic", model_id="claude-sonnet-5")],
    ) as stream:
        result = await stream.collect()
    print(result.text)
    print(result.provider_used, result.model_used)


if __name__ == "__main__":
    asyncio.run(main())

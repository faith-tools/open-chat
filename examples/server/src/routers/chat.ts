import { Hono } from 'hono';
import { getCookie } from 'hono/cookie';
import {
  streamText,
  convertToModelMessages,
  type UIMessage,
  stepCountIs,
  type ModelMessage
} from 'ai';
import { createOpenRouter } from '@openrouter/ai-sdk-provider';
import { decrypt } from '@/lib/crypto';
import { MCPClientManager } from 'agents/mcp/client';

interface MCPServerConfig {
  id: string
  name: string
  url: string
  enabled: boolean
  // Optional OAuth access token forwarded from the browser (POC)
  accessToken?: string
  // Optional API key forwarded from the browser (client encrypts at rest)
  apiKey?: string
  // Preferred header scheme when using API key
  headerScheme?: 'authorization-bearer' | 'x-api-key'
  // Client preference for auth method
  authPreference?: 'oauth' | 'api-key'
}

// Taken from use-mcp Repo
const systemPrompt = {
  role: 'system' as const,
  content: `
    - When calling MCP server tools, you should prioritize UI tool calls if they exist.
    - Do not wrap your responses in html tags.
    - Do not apply any formatting to your responses.
    - You are an expert conversational chatbot. Your objective is to be as helpful as possible.
    - You must keep your responses relevant to the user's prompt.
    - You must respond with a maximum of 512 tokens (300 words).
    - You must respond clearly and concisely, and explain your logic if required.
    - You must not provide any personal information.
    - Do not respond with your own personal opinions, and avoid topics unrelated to the user's prompt.
    - Be extremely concise. Sacrifice grammar for the sake of concision.
  `,
} as ModelMessage;

export const chatRouter = new Hono();



// Handle POST /api/chat
const chatRoute = chatRouter.post('/', async (c) => {
  try {
    const body = await c.req.json().catch(() => ({}));
    const { messages, model, reasoning, mcpServers }: {
      messages: UIMessage[];
      model: string;
      reasoning: boolean;
      mcpServers?: MCPServerConfig[]
    } = body ?? {};

    if (!model) {
      return c.json({ error: 'Missing model' }, 400);
    }
    if (!Array.isArray(messages)) {
      return c.json({ error: 'Invalid messages' }, 400);
    }

    const secret = process.env.ENCRYPTION_SECRET;
    if (!secret) {
      return c.json({ error: 'Server not configured' }, 500);
    }

    // Load encrypted key from HttpOnly cookie
    const encryptedKey = getCookie(c, 'ork');
    if (!encryptedKey) {
      return c.json({ error: 'Not connected to OpenRouter' }, 401);
    }

    const apiKey = decrypt(encryptedKey, secret);
    const openrouter = createOpenRouter({ apiKey });

    console.log(mcpServers)

    const manager = new MCPClientManager("open-chat-server", "1.0.0");

    for (const mcpServer of mcpServers ?? []) {
      if (!mcpServer.enabled) continue;
      const headers: Record<string, string> = {
        Accept: 'application/json, text/event-stream',
        'MCP-Protocol-Version': '2025-06-18',
      };
      const accessToken = mcpServer.accessToken;
      const apiKey = mcpServer.apiKey;
      const pref = mcpServer.authPreference ?? (accessToken ? 'oauth' : (apiKey ? 'api-key' : undefined));
      if (pref === 'oauth' && accessToken) {
        headers.Authorization = `Bearer ${accessToken}`;
      } else if (pref === 'api-key' && apiKey) {
        if (mcpServer.headerScheme === 'x-api-key') {
          headers['X-API-Key'] = apiKey;
        } else {
          headers.Authorization = `Bearer ${apiKey}`;
        }
      } else if (accessToken) {
        headers.Authorization = `Bearer ${accessToken}`;
      } else if (apiKey) {
        if (mcpServer.headerScheme === 'x-api-key') {
          headers['X-API-Key'] = apiKey;
        } else {
          headers.Authorization = `Bearer ${apiKey}`;
        }
      }

      // Try streamable-http first, fallback to SSE if it fails
      let connected = false;
      try {
        await manager.connect(mcpServer.url, {
          transport: { type: "streamable-http", headers } as any, // Type definition incomplete
        });
        connected = true;
      } catch (error) {
        console.warn(`Failed to connect to ${mcpServer.url} with streamable-http, trying SSE:`, error);
        try {
          await manager.connect(mcpServer.url, {
            transport: { type: "sse", headers } as any, // Type definition incomplete
          });
          connected = true;
        } catch (sseError) {
          console.error(`Failed to connect to ${mcpServer.url} with both transports:`, sseError);
          // Skip this server
        }
      }
    }

    const tools = await manager.getAITools();

    const result = streamText({
      model: openrouter.chat(model),
      messages: [systemPrompt, ...convertToModelMessages(messages)],
      stopWhen: stepCountIs(5),
      tools,
      onFinish: async () => {
        await manager.dispose();
      },
    });
    return result.toUIMessageStreamResponse({
      sendReasoning: reasoning,
    });
  } catch (error: any) {
    console.error('Chat error:', error);
    return c.json({ error: 'Internal server error' }, 500);
  }
});

export type ChatRouteType = typeof chatRoute;

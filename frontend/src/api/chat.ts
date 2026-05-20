export type AgentEvent = {
  type: string;
  label: string;
  priority: 1 | 2 | 3;
};

export type ChatResponse = {
  reply: string;
  events: AgentEvent[];
};

export async function sendChatMessage(message: string): Promise<ChatResponse> {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ message }),
  });

  if (!response.ok) {
    throw new Error('发送消息失败，请检查后端服务是否启动。');
  }

  return response.json();
}


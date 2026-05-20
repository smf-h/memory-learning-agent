import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from 'react';
import { SendHorizontal, Sparkles } from 'lucide-react';
import { sendChatMessage } from './api/chat';
import { ChatMessage, MessageBubble } from './components/MessageBubble';

const starterMessages: ChatMessage[] = [
  {
    id: 'welcome',
    role: 'assistant',
    content:
      '你好，我是你的记忆型 AI 学习助手。你可以直接告诉我今天学了什么、哪里卡住了，或者问我目前有哪些薄弱点。',
  },
];

export function App() {
  const [messages, setMessages] = useState<ChatMessage[]>(starterMessages);
  const [input, setInput] = useState('');
  const [isSending, setIsSending] = useState(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isSending]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = input.trim();
    if (!text || isSending) return;

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: text,
    };

    setMessages((current) => [...current, userMessage]);
    setInput('');
    setIsSending(true);

    try {
      const result = await sendChatMessage(text);
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: result.reply,
          events: result.events,
        },
      ]);
    } catch (error) {
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content:
            error instanceof Error
              ? error.message
              : '请求失败，请稍后再试。',
        },
      ]);
    } finally {
      setIsSending(false);
    }
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  return (
    <main className="min-h-screen bg-[#f5efe2] text-[#26231f]">
      <div className="mx-auto flex min-h-screen w-full max-w-5xl flex-col px-4 py-6 sm:px-8">
        <header className="mb-5 flex items-center justify-between border-b border-[#d7cbb9] pb-4">
          <div>
            <p className="text-xs uppercase tracking-[0.24em] text-[#7c6f5d]">
              Memory Learning Agent
            </p>
            <h1 className="font-display text-3xl text-[#1e4d4a]">
              记忆型 AI 学习助手
            </h1>
          </div>
          <div className="hidden items-center gap-2 rounded-md border border-[#cfc2af] bg-[#fffaf0] px-3 py-2 text-sm text-[#5d554a] sm:flex">
            <Sparkles className="h-4 w-4" />
            纯聊天 · 记忆治理 · 复习建议
          </div>
        </header>

        <section className="flex flex-1 flex-col rounded-md border border-[#d7cbb9] bg-[#fffdf8] shadow-[0_18px_50px_rgba(72,60,42,0.12)]">
          <div className="flex-1 space-y-4 overflow-y-auto p-4 sm:p-6">
            {messages.map((message) => (
              <MessageBubble key={message.id} message={message} />
            ))}
            {isSending ? (
              <div className="text-sm text-[#766c5f]">正在整理学习记忆...</div>
            ) : null}
            <div ref={bottomRef} />
          </div>

          <form
            className="border-t border-[#d7cbb9] bg-[#f8f1e6] p-3 sm:p-4"
            onSubmit={handleSubmit}
          >
            <div className="flex items-end gap-3">
              <textarea
                className="min-h-12 flex-1 resize-none rounded-md border border-[#cabca7] bg-white px-4 py-3 text-sm leading-6 outline-none transition focus:border-[#1e4d4a] focus:ring-2 focus:ring-[#1e4d4a]/20"
                placeholder="例如：我今天学了 JavaScript 闭包，但作用域链还是分不清。"
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={handleKeyDown}
                rows={2}
              />
              <button
                className="grid h-12 w-12 place-items-center rounded-md bg-[#1e4d4a] text-white transition hover:bg-[#183f3d] disabled:cursor-not-allowed disabled:opacity-60"
                disabled={isSending}
                type="submit"
                title="发送"
              >
                <SendHorizontal className="h-5 w-5" />
              </button>
            </div>
          </form>
        </section>
      </div>
    </main>
  );
}

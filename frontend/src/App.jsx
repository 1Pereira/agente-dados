import { useState, useRef, useEffect, useCallback } from 'react';
import ReactMarkdown from 'react-markdown';
import { Send, FileText, Loader2, Bot, User, Upload, Plus, Trash2, MessageSquare } from 'lucide-react';
import { sendMessage, uploadFile } from './services/api';
import './App.css';

// localStorage helpers
const STORAGE_KEY = 'agente-dados-history';

function loadConversations() {
  try {
    const data = localStorage.getItem(STORAGE_KEY);
    return data ? JSON.parse(data) : [];
  } catch { return []; }
}

function saveConversations(conversations) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
}

function createConversation(fileName = '') {
  return {
    id: Date.now().toString(),
    title: 'Novo Chat',
    messages: [],
    fileName,
    date: new Date().toLocaleDateString('pt-BR'),
  };
}

function App() {
  const [conversations, setConversations] = useState(() => loadConversations());
  const [activeId, setActiveId] = useState(null);
  const [inputMessage, setInputMessage] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);

  // Get active conversation
  const activeConv = conversations.find(c => c.id === activeId) || null;
  const messages = activeConv?.messages || [];
  const fileName = activeConv?.fileName || '';

  // Persist conversations
  useEffect(() => {
    saveConversations(conversations);
  }, [conversations]);

  // Auto-scroll
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Create new chat
  const handleNewChat = () => {
    const conv = createConversation();
    setConversations(prev => [conv, ...prev]);
    setActiveId(conv.id);
  };

  // Delete a conversation
  const handleDeleteConv = (e, id) => {
    e.stopPropagation();
    setConversations(prev => prev.filter(c => c.id !== id));
    if (activeId === id) setActiveId(null);
  };

  // Update active conversation helper
  const updateActiveConv = (updater) => {
    setConversations(prev =>
      prev.map(c => c.id === activeId ? updater(c) : c)
    );
  };

  // File upload handler
  const handleFileUpload = async (file) => {
    if (!file || !file.name.endsWith('.csv')) return;
    setIsUploading(true);
    try {
      const result = await uploadFile(file);
      if (result.filename) {
        // Update or create conversation with the filename
        if (!activeId) {
          const conv = createConversation(result.filename);
          conv.title = result.filename;
          setConversations(prev => [conv, ...prev]);
          setActiveId(conv.id);
        } else {
          updateActiveConv(c => ({ ...c, fileName: result.filename, title: c.title === 'Novo Chat' ? result.filename : c.title }));
        }
      }
    } catch (error) {
      console.error('Upload failed:', error);
    } finally {
      setIsUploading(false);
    }
  };

  // Drag and drop handlers
  const handleDragOver = useCallback((e) => {
    e.preventDefault();
    setIsDragOver(true);
  }, []);

  const handleDragLeave = useCallback((e) => {
    e.preventDefault();
    setIsDragOver(false);
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files[0];
    handleFileUpload(file);
  }, [activeId]);

  // File picker
  const handleFilePick = (e) => {
    const file = e.target.files[0];
    handleFileUpload(file);
    e.target.value = '';
  };

  // Send message
  const handleSendMessage = async (e) => {
    e.preventDefault();
    if (!inputMessage.trim() || !fileName) return;

    // Create conversation if none active
    let currentId = activeId;
    if (!currentId) {
      const conv = createConversation(fileName);
      setConversations(prev => [conv, ...prev]);
      setActiveId(conv.id);
      currentId = conv.id;
    }

    const userMsg = { role: 'user', content: inputMessage };

    // Update conversation with user message + auto-title
    setConversations(prev =>
      prev.map(c => {
        if (c.id !== currentId) return c;
        const newTitle = c.title === 'Novo Chat' ? inputMessage.slice(0, 40) + (inputMessage.length > 40 ? '...' : '') : c.title;
        return { ...c, messages: [...c.messages, userMsg], title: newTitle };
      })
    );

    setInputMessage('');
    setIsLoading(true);

    try {
      // Get current messages for history (before adding this new one)
      const currentConv = conversations.find(c => c.id === currentId);
      const historico = currentConv ? currentConv.messages : [];
      const response = await sendMessage(inputMessage, fileName, historico);

      let finalContent = '';
      if (typeof response === 'string') {
        finalContent = response;
      } else if (Array.isArray(response)) {
        finalContent = response.map(item => item.content || item.text || JSON.stringify(item)).join('\n');
      } else if (typeof response === 'object' && response !== null) {
        finalContent = response.content || response.text || JSON.stringify(response);
      } else {
        finalContent = String(response);
      }

      const agentMsg = { role: 'agent', content: finalContent };
      setConversations(prev =>
        prev.map(c => c.id === currentId ? { ...c, messages: [...c.messages, agentMsg] } : c)
      );
    } catch {
      const errMsg = { role: 'agent', content: 'Desculpe, ocorreu um erro ao se comunicar com o servidor.' };
      setConversations(prev =>
        prev.map(c => c.id === currentId ? { ...c, messages: [...c.messages, errMsg] } : c)
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app-container">

      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <h1>
            <Bot size={28} color="#818cf8" />
            Agente de Dados
          </h1>
          <p>Seu assistente de ciência de dados turbinado com IA.</p>
        </div>

        {/* New Chat Button */}
        <button className="new-chat-btn" onClick={handleNewChat}>
          <Plus size={18} />
          Novo Chat
        </button>

        {/* Conversation List */}
        <div className="conversation-list">
          {conversations.map(conv => (
            <div
              key={conv.id}
              className={`conversation-item ${conv.id === activeId ? 'active' : ''}`}
              onClick={() => setActiveId(conv.id)}
            >
              <MessageSquare size={16} />
              <div className="conv-info">
                <span className="conv-title">{conv.title}</span>
                <span className="conv-date">{conv.date}</span>
              </div>
              <button
                className="conv-delete"
                onClick={(e) => handleDeleteConv(e, conv.id)}
                title="Excluir conversa"
              >
                <Trash2 size={14} />
              </button>
            </div>
          ))}
        </div>

        {/* Status */}
        <div className="status-indicator">
          <div className="status-badge">
            <span className="status-dot"></span>
            <span className="status-text">Sistema Operante</span>
          </div>
        </div>
      </aside>

      {/* Main Chat Area */}
      <main className="main-chat">

        <header className="chat-header-shadow" />

        <div className="messages-list">
          {!activeConv ? (
            /* No conversation selected — show upload zone */
            <div
              className={`drop-zone ${isDragOver ? 'drag-over' : ''}`}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv"
                onChange={handleFilePick}
                style={{ display: 'none' }}
              />
              {isUploading ? (
                <>
                  <Loader2 size={48} className="spin" />
                  <h2>Enviando arquivo...</h2>
                </>
              ) : (
                <>
                  <Upload size={48} />
                  <h2>Arraste um arquivo CSV aqui</h2>
                  <p>ou clique para selecionar</p>
                  <span className="drop-zone-hint">Aceita arquivos .csv</span>
                </>
              )}
            </div>
          ) : messages.length === 0 ? (
            /* Conversation with file but no messages yet */
            <div className="empty-state">
              <Bot size={64} />
              <h2>Arquivo: {fileName}</h2>
              <p>Faça uma pergunta sobre o seu dataset para começar a análise.</p>

              <button
                className="change-file-btn"
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload size={16} />
                Trocar arquivo
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv"
                onChange={handleFilePick}
                style={{ display: 'none' }}
              />
            </div>
          ) : (
            /* Messages */
            messages.map((msg, index) => (
              <div key={index} className={`message-wrapper ${msg.role}`}>
                <div className={`avatar ${msg.role}`}>
                  {msg.role === 'user' ? <User size={20} /> : <Bot size={22} />}
                </div>
                <div className={`message-content ${msg.role}`}>
                  {msg.role === 'agent' ? (
                    <div className="markdown-content">
                      <ReactMarkdown>{msg.content}</ReactMarkdown>
                    </div>
                  ) : (
                    <p style={{ whiteSpace: 'pre-wrap' }}>{msg.content}</p>
                  )}
                </div>
              </div>
            ))
          )}

          {isLoading && (
            <div className="loading-wrapper">
              <div className="avatar agent">
                <Bot size={22} color="#818cf8" />
              </div>
              <div className="loading-content">
                <Loader2 size={18} className="spin" />
                <span className="loading-text">Processando informações...</span>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* Input Area */}
        <div className="input-area">
          <div className="input-container">
            <form onSubmit={handleSendMessage} className="chat-form">
              <input
                type="text"
                value={inputMessage}
                onChange={(e) => setInputMessage(e.target.value)}
                placeholder={fileName ? `Pergunte algo sobre ${fileName}...` : 'Selecione um arquivo CSV primeiro...'}
                className="chat-input"
                disabled={isLoading || !fileName}
              />
              <button
                type="submit"
                disabled={isLoading || !inputMessage.trim() || !fileName}
                className="submit-btn"
              >
                {isLoading ? <Loader2 size={20} className="spin" /> : <Send size={20} />}
              </button>
            </form>
            <p className="disclaimer">
              Agente de Dados pode cometer erros. Considere verificar informações importantes.
            </p>
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;

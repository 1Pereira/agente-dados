import axios from 'axios';

const api = axios.create({
    baseURL: 'http://localhost:8000',
});

export const sendMessage = async (message, filePath, historico = []) => {
    try {
        const response = await api.post('/chat', {
            mensagens: message,
            file_path: filePath,
            historico: historico,
        });
        return response.data.resposta;
    } catch (error) {
        console.error('Error sending message:', error);
        throw error;
    }
};

export const uploadFile = async (file) => {
  try {
    const formData = new FormData();
    formData.append('file', file);
    const response = await api.post('/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return response.data;
  } catch (error) {
    console.error('Error uploading file:', error);
    throw error;
  }
};

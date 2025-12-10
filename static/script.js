// DOM Elements
const fileInput = document.getElementById('fileInput');
const uploadArea = document.getElementById('uploadArea');
const uploadProgress = document.getElementById('uploadProgress');
const uploadStatus = document.getElementById('uploadStatus');
const questionInput = document.getElementById('questionInput');
const askButton = document.getElementById('askButton');
const answerSection = document.getElementById('answerSection');
const answerContent = document.getElementById('answerContent');
const sourcesList = document.getElementById('sourcesList');
const clearButton = document.getElementById('clearButton');
const statusText = document.getElementById('statusText');
const docInfo = document.getElementById('docInfo');

// State
let documentLoaded = false;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
    checkStatus();
});

function setupEventListeners() {
    // Upload area click
    uploadArea.addEventListener('click', () => {
        if (!uploadProgress.classList.contains('hidden')) return;
        fileInput.click();
    });

    // File input change
    fileInput.addEventListener('change', handleFileSelect);

    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        
        const files = e.dataTransfer.files;
        if (files.length > 0 && files[0].type === 'application/pdf') {
            handleFileUpload(files[0]);
        } else {
            alert('Please drop a PDF file');
        }
    });

    // Ask button
    askButton.addEventListener('click', handleQuestion);

    // Enter key in question input
    questionInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && e.ctrlKey) {
            handleQuestion();
        }
    });

    // Clear button
    clearButton.addEventListener('click', handleClear);
}

function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleFileUpload(file);
    }
}

async function handleFileUpload(file) {
    if (!file.name.endsWith('.pdf')) {
        alert('Please select a PDF file');
        return;
    }

    // Show progress
    document.querySelector('.upload-prompt').classList.add('hidden');
    uploadProgress.classList.remove('hidden');
    uploadStatus.textContent = 'Processing document...';

    // Create form data
    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });

        const result = await response.json();

        if (response.ok) {
            uploadStatus.textContent = 'Document processed successfully!';
            setTimeout(() => {
                uploadProgress.classList.add('hidden');
                document.querySelector('.upload-prompt').classList.remove('hidden');
            }, 2000);

            // Update status
            documentLoaded = true;
            statusText.textContent = 'Document Loaded';
            docInfo.textContent = `${result.stats.total_indexed} chunks indexed`;

            // Enable question input
            questionInput.disabled = false;
            askButton.disabled = false;
        } else {
            throw new Error(result.detail || 'Upload failed');
        }
    } catch (error) {
        uploadStatus.textContent = `Error: ${error.message}`;
        setTimeout(() => {
            uploadProgress.classList.add('hidden');
            document.querySelector('.upload-prompt').classList.remove('hidden');
        }, 3000);
    }
}

async function handleQuestion() {
    const question = questionInput.value.trim();
    
    if (!question) {
        alert('Please enter a question');
        return;
    }

    if (!documentLoaded) {
        alert('Please upload a document first');
        return;
    }

    // Disable button during processing
    askButton.disabled = true;
    askButton.innerHTML = '<span>Processing...</span>';

    try {
        const response = await fetch('/api/query', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                question: question,
                top_k: 5
            })
        });

        const result = await response.json();

        if (response.ok) {
            displayAnswer(result);
        } else {
            throw new Error(result.detail || 'Query failed');
        }
    } catch (error) {
        alert(`Error: ${error.message}`);
    } finally {
        askButton.disabled = false;
        askButton.innerHTML = '<span>Ask Question</span><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="22" y1="2" x2="11" y2="13"></line><polygon points="22 2 15 22 11 13 2 9 22 2"></polygon></svg>';
    }
}

function displayAnswer(result) {
    // Show answer section
    answerSection.classList.remove('hidden');

    // Display answer
    answerContent.textContent = result.answer;

    // Display sources
    sourcesList.innerHTML = '';
    
    if (result.sources && result.sources.length > 0) {
        console.log('TOTAL SOURCES:', result.sources.length);
        result.sources.forEach((source, idx) => {
            console.log(`Source ${idx}:`, source.type, 'Page:', source.page);
            const sourceItem = document.createElement('div');
            sourceItem.className = 'source-item';
            
            // DEBUG
            if (source.type === 'table') {
                console.log('TABLE FOUND! Full source:', JSON.stringify(source, null, 2));
                console.log('table_html exists?', 'table_html' in source);
                console.log('table_html value:', source.table_html);
            }
            
            let contentHtml = '';
            
            // Handle different content types
            if (source.type === 'table') {
                // SIMPLE TEXT TABLE - GUARANTEED TO WORK
                let tableText = '📊 TABLE FROM PAGE ' + source.page + '\n\n';
                
                if (source.headers && source.rows) {
                    // Create simple text table
                    const maxCols = Math.max(source.headers.length, ...source.rows.map(r => r.length));
                    
                    // Headers
                    tableText += '| ' + source.headers.map(h => (h || '').toString().substring(0, 30)).join(' | ') + ' |\n';
                    tableText += '|' + source.headers.map(() => '---').join('|') + '|\n';
                    
                    // Rows (first 20 only)
                    const rowsToShow = source.rows.slice(0, 20);
                    for (let row of rowsToShow) {
                        tableText += '| ' + row.map(c => (c || '').toString().substring(0, 30)).join(' | ') + ' |\n';
                    }
                    
                    if (source.rows.length > 20) {
                        tableText += '\n... (' + (source.rows.length - 20) + ' more rows) ...\n';
                    }
                }
                
                contentHtml = '<div style="background:#fffef5;padding:20px;border:3px solid #d4a017;border-radius:10px;margin:15px 0;"><pre style="font-family:monospace;font-size:12px;line-height:1.8;color:#000;overflow-x:auto;white-space:pre;margin:0;">' + tableText + '</pre></div>';
                
            } else if (source.type === 'image') {
                // CHARTS/IMAGES DISPLAY
                contentHtml = '<div style="background:#fffef5;padding:20px;border:3px solid #d4a017;border-radius:10px;margin:15px 0;">';
                contentHtml += '<h4 style="margin:0 0 15px 0;color:#d4a017;">📊 CHART/IMAGE - Page ' + source.page + '</h4>';
                
                if (source.image_path) {
                    const imgPath = source.image_path.replace(/\\/g, '/');
                    contentHtml += '<img src="/' + imgPath + '" style="max-width:100%;height:auto;border:2px solid #ddd;border-radius:5px;display:block;margin:10px auto;" onerror="this.parentElement.innerHTML+=\'<p style=color:red>Image not found: ' + imgPath + '</p>\'" />';
                }
                
                if (source.ocr_text || source.content) {
                    contentHtml += '<div style="margin-top:15px;padding:15px;background:#fff;border-left:4px solid #d4a017;"><strong>Text in Chart:</strong><br>' + (source.ocr_text || source.content) + '</div>';
                }
                
                contentHtml += '</div>';
            } else {
                contentHtml = '<div class="source-content" style="padding:15px;">' + source.content + '</div>';
            }
            
            // Create source item structure
            const headerDiv = document.createElement('div');
            headerDiv.className = 'source-header';
            headerDiv.innerHTML = `
                <span class="source-type">${source.type}</span>
                <span class="source-meta">Page ${source.page}</span>
            `;
            
            const contentDiv = document.createElement('div');
            contentDiv.innerHTML = contentHtml;
            
            sourceItem.appendChild(headerDiv);
            sourceItem.appendChild(contentDiv);
            
            sourcesList.appendChild(sourceItem);
        });
    }

    // Scroll to answer
    answerSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

async function handleClear() {
    if (!confirm('Are you sure you want to clear all data?')) {
        return;
    }

    try {
        const response = await fetch('/api/clear', {
            method: 'POST'
        });

        const result = await response.json();

        if (response.ok) {
            // Reset UI
            documentLoaded = false;
            statusText.textContent = 'Ready';
            docInfo.textContent = '';
            questionInput.value = '';
            questionInput.disabled = true;
            askButton.disabled = true;
            answerSection.classList.add('hidden');
            fileInput.value = '';

            alert('All data cleared successfully');
        } else {
            throw new Error(result.detail || 'Clear failed');
        }
    } catch (error) {
        alert(`Error: ${error.message}`);
    }
}

async function checkStatus() {
    try {
        const response = await fetch('/api/status');
        const result = await response.json();

        if (result.document_loaded && result.total_chunks > 0) {
            documentLoaded = true;
            statusText.textContent = 'Document Loaded';
            docInfo.textContent = `${result.total_chunks} chunks indexed`;
            questionInput.disabled = false;
            askButton.disabled = false;
        } else {
            documentLoaded = false;
            statusText.textContent = 'Ready';
            docInfo.textContent = '';
            questionInput.disabled = true;
            askButton.disabled = true;
        }
    } catch (error) {
        console.error('Status check failed:', error);
        statusText.textContent = 'Ready';
        documentLoaded = false;
    }
}

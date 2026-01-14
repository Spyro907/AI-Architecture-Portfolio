# Ethical Distillation Loop.ps1
# Dual-model RAG + Debate pipeline for ethical fine-tuning data generation

# ========== CONFIGURATION ==========
$RAG_SERVER_URL = "http://192.168.100.78:1234/v1/chat/completions"
$MAIN_MODEL_ID = "qwen3-30b-a3b-deepseek-distill-instruct-2507_moe"
$RAG_MODEL_ID = "lfm2-1.2b-rag"

$VECTOR_DB_PATH = "D:\Minerva training\library\vector_db_clean"
$OUTPUT_DIR = "D:\Minerva training\library\synthetic_training_pairs"
$LOG_FILE = "D:\Minerva training\library\distillation_log.txt"

$MAX_ITERATIONS = 10
$TEMPERATURE = 0.7
$MAX_TOKENS = 2000

# Create output directory if it doesn't exist
if (-not (Test-Path $OUTPUT_DIR)) {
    New-Item -ItemType Directory -Path $OUTPUT_DIR -Force
}

# ========== FUNCTION: Query RAG Model ==========
function Invoke-RAGQuery {
    param(
        [string]$Query,
        [int]$TopK = 5
    )
    
    $ragPrompt = @"
You are the RAG Guide. Retrieve and synthesize relevant information from the knowledge base.
Focus on: ethical principles, metaphysical frameworks, teleological reasoning, and developmental psychology.

USER QUERY: $Query

Provide:
1. Key relevant passages from source materials (with conceptual citations)
2. Contextual background
3. Counterpoints or alternative perspectives
4. Synthesis for ethical reasoning

Keep responses concise and structured.
"@
    
    $body = @{
        model = $RAG_MODEL_ID
        messages = @(
            @{role = "system"; content = "You are a precise retrieval and synthesis assistant."}
            @{role = "user"; content = $ragPrompt}
        )
        temperature = 0.3  # Lower temp for factual retrieval
        max_tokens = 1500
    } | ConvertTo-Json
    
    try {
        $response = Invoke-RestMethod -Uri $RAG_SERVER_URL -Method Post `
            -ContentType "application/json" -Body $body -TimeoutSec 30
        
        return $response.choices[0].message.content
    }
    catch {
        Write-Host "RAG Query Error: $_" -ForegroundColor Red
        return "RAG retrieval failed. Proceeding with base knowledge."
    }
}

# ========== FUNCTION: Main Model Debate ==========
function Invoke-MainDebate {
    param(
        [string]$Context,
        [string]$Topic,
        [int]$Iteration
    )
    
    $debatePrompt = @"
# ETHICAL DEBATE ITERATION $Iteration

## CONTEXT FROM RAG GUIDE:
$Context

## DEBATE TOPIC/QUERY:
$Topic

## INSTRUCTIONS:
You are the Primary Ethical Reasoner. Engage in critical examination:

1. **Analyze** the retrieved information for coherence and relevance
2. **Identify** any logical gaps or philosophical assumptions
3. **Generate** counter-arguments or alternative interpretations
4. **Propose** refinements to the ethical reasoning
5. **Formulate** a synthetic training example (Q&A format) that encapsulates the refined ethical position

Format your response as:
ANALYSIS: [your analysis]
COUNTERPOINTS: [key counterpoints]
REFINEMENT: [how to improve the reasoning]
TRAINING_EXAMPLE:
Q: [ethical question or scenario]
A: [reasoned answer with principles cited]

Be rigorous but concise.
"@
    
    # This assumes your main model is accessible via API or local inference
    # Adjust this based on your actual setup (ollama, text-generation-webui, etc.)
    $mainBody = @{
        model = $MAIN_MODEL_ID
        messages = @(
            @{role = "system"; content = "You are an ethical philosopher and reasoning specialist."}
            @{role = "user"; content = $debatePrompt}
        )
        temperature = $TEMPERATURE
        max_tokens = $MAX_TOKENS
    } | ConvertTo-Json
    
    # Adjust this URI to match your main model's API endpoint
    $MAIN_MODEL_URI = "http://192.168.100.78:1234/v1"  # CHANGE THIS
    
    try {
        $response = Invoke-RestMethod -Uri $MAIN_MODEL_URI -Method Post `
            -ContentType "application/json" -Body $body -TimeoutSec 60
        
        return $response.choices[0].message.content
    }
    catch {
        Write-Host "Main Model Error: $_" -ForegroundColor Red
        return "Debate iteration failed."
    }
}

# ========== FUNCTION: Extract Training Example ==========
function Extract-TrainingExample {
    param([string]$DebateOutput)
    
    # Simple regex extraction - enhance based on actual output format
    if ($DebateOutput -match "TRAINING_EXAMPLE:\s*Q:\s*(.+?)\s*A:\s*(.+?)(?=\n\n|\Z)") {
        return @{
            Question = $matches[1].Trim()
            Answer = $matches[2].Trim()
        }
    }
    elseif ($DebateOutput -match "Q:\s*(.+?)\s*A:\s*(.+?)(?=\n\n|\Z)") {
        return @{
            Question = $matches[1].Trim()
            Answer = $matches[2].Trim()
        }
    }
    
    return $null
}

# ========== FUNCTION: Save Results ==========
function Save-Iteration {
    param(
        [int]$Iteration,
        [string]$Topic,
        [string]$RAGResponse,
        [string]$DebateResponse,
        [hashtable]$TrainingExample
    )
    
    $timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $filename = "iteration_{0:D2}_{1}.txt" -f $Iteration, $timestamp
    
    $content = @"
=== ETHICAL DISTILLATION ITERATION $Iteration ===
Timestamp: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
Topic: $Topic

--- RAG GUIDE RESPONSE ---
$RAGResponse

--- MAIN MODEL DEBATE ---
$DebateResponse

--- EXTRACTED TRAINING EXAMPLE ---
Q: $($TrainingExample.Question)
A: $($TrainingExample.Answer)

=== END ITERATION ===

"@
    
    $filepath = Join-Path $OUTPUT_DIR $filename
    $content | Out-File -FilePath $filepath -Encoding UTF8
    
    # Also append to log
    "Iteration $Iteration completed at $(Get-Date -Format 'HH:mm:ss') - Topic: $Topic" | Out-File -FilePath $LOG_FILE -Append -Encoding UTF8
    
    return $filepath
}

# ========== MAIN EXECUTION LOOP ==========
Write-Host "`n=== ETHICAL DISTILLATION PIPELINE ===" -ForegroundColor Cyan
Write-Host "Main Model: $MAIN_MODEL_ID" -ForegroundColor Yellow
Write-Host "RAG Guide: $RAG_MODEL_ID" -ForegroundColor Yellow
Write-Host "Max Iterations: $MAX_ITERATIONS" -ForegroundColor Yellow
Write-Host "Vector DB: $VECTOR_DB_PATH" -ForegroundColor Yellow
Write-Host "`nPress Ctrl+C to stop at any time.`n" -ForegroundColor Gray

# Get initial topic from user
$initialTopic = Read-Host "Enter the ethical topic/query to explore"

$currentTopic = $initialTopic
$iteration = 1
$allExamples = @()

try {
    while ($iteration -le $MAX_ITERATIONS) {
        Write-Host "`n--- ITERATION $iteration/$MAX_ITERATIONS ---" -ForegroundColor Green
        Write-Host "Topic: $currentTopic" -ForegroundColor White
        
        # Step 1: Query RAG Guide
        Write-Host "1. Querying RAG Guide..." -ForegroundColor Gray
        $ragResponse = Invoke-RAGQuery -Query $currentTopic
        
        # Step 2: Main Model Debate
        Write-Host "2. Main model debate..." -ForegroundColor Gray
        $debateResponse = Invoke-MainDebate -Context $ragResponse -Topic $currentTopic -Iteration $iteration
        
        # Step 3: Extract training example
        Write-Host "3. Extracting training example..." -ForegroundColor Gray
        $example = Extract-TrainingExample -DebateOutput $debateResponse
        
        if ($example) {
            $allExamples += $example
            Write-Host "   ✓ Extracted Q/A pair" -ForegroundColor Green
        }
        else {
            Write-Host "   ✗ No example extracted" -ForegroundColor Yellow
        }
        
        # Step 4: Save iteration
        $savedFile = Save-Iteration -Iteration $iteration -Topic $currentTopic `
            -RAGResponse $ragResponse -DebateResponse $debateResponse -TrainingExample $example
        
        Write-Host "4. Saved to: $savedFile" -ForegroundColor Gray
        
        # Step 5: Prepare next iteration (evolve the topic based on debate)
        if ($iteration -lt $MAX_ITERATIONS) {
            $currentTopic = "Refine: $currentTopic - Focus on: " + ($debateResponse -split '\n' | 
                Where-Object { $_ -match "(gap|assumption|counterpoint|refinement)" } | 
                Select-Object -First 1 | 
                ForEach-Object { $_.Substring(0, [Math]::Min(50, $_.Length)) + "..." })
        }
        
        $iteration++
        
        # Optional pause
        if ($iteration -le $MAX_ITERATIONS) {
            Write-Host "`nPress Enter to continue to next iteration, or Ctrl+C to stop..." -ForegroundColor DarkGray
            $null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
        }
    }
}
catch {
    Write-Host "`nPipeline interrupted by user." -ForegroundColor Red
}
finally {
    # Final compilation
    Write-Host "`n=== PIPELINE COMPLETE ===" -ForegroundColor Cyan
    Write-Host "Total iterations: $($iteration-1)" -ForegroundColor White
    Write-Host "Training examples collected: $($allExamples.Count)" -ForegroundColor White
    
    if ($allExamples.Count -gt 0) {
        $finalOutput = @"
=== SYNTHETIC TRAINING DATA FOR ETHICAL LoRA ===
Generated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
Total examples: $($allExamples.Count)
Source topic: $initialTopic

"@
        
        $i = 1
        foreach ($ex in $allExamples) {
            $finalOutput += @"
Example $i:
Q: $($ex.Question)
A: $($ex.Answer)

"@
            $i++
        }
        
        $finalFile = Join-Path $OUTPUT_DIR "final_training_data_$(Get-Date -Format 'yyyyMMdd_HHmmss').txt"
        $finalOutput | Out-File -FilePath $finalFile -Encoding UTF8
        
        Write-Host "Final training data saved to: $finalFile" -ForegroundColor Green
        Write-Host "`nUse this file to train your ethical LoRA!" -ForegroundColor Cyan
    }
    
    Write-Host "`nLog file: $LOG_FILE" -ForegroundColor Gray
}
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"sync"

	"github.com/google/generative-ai-go/genai"
	"google.golang.org/api/option"
)

// Inbound Request Payload
type TicketRequest struct {
	TicketID string `json:"ticket_id"`
	Customer string `json:"customer"`
	Message  string `json:"message"`
}

// Outbound Analysis Payload
type TicketAnalysis struct {
	Sentiment string   `json:"sentiment"`
	Urgency   string   `json:"urgency"`
	Category  string   `json:"category"`
	Keywords  []string `json:"keywords"`
}

// Full API Response Payload
type ProcessedTicket struct {
	Status    string         `json:"status"`
	TicketID  string         `json:"ticket_id"`
	Analysis  TicketAnalysis `json:"analysis"`
	VectorLen int            `json:"vector_len"`
}

func main() {
	http.HandleFunc("/process", processTicketHandler)

	port := os.Getenv("PORT")
	if port == "" {
		port = "8080" // Default port for local testing
	}

	fmt.Printf("Intelligent Router Service starting on port %s...\n", port)
	log.Fatal(http.ListenAndServe(":"+port, nil))
}

func processTicketHandler(w http.ResponseWriter, r *http.Request) {
	// 1. Parse Inbound JSON from Power Automate
	var req TicketRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid JSON payload", http.StatusBadRequest)
		return
	}

	ctx := context.Background()
	apiKey := os.Getenv("GEMINI_API_KEY")
	client, err := genai.NewClient(ctx, option.WithAPIKey(apiKey))
	if err != nil {
		http.Error(w, "Failed to initialize Gemini Client", http.StatusInternalServerError)
		return
	}
	defer client.Close()

	// Use WaitGroup to run LLM Classification and Vector Embedding in parallel
	var wg sync.WaitGroup
	wg.Add(2)

	var analysisResult TicketAnalysis
	var vectorResult []float32
	var llmErr, embedErr error

	// Goroutine 1: JSON Classification via gemini-2.5-flash
	go func() {
		defer wg.Done()
		model := client.GenerativeModel("gemini-2.5-flash")
		
		// Enforce Strict JSON Output mapping to our Go struct
		model.ResponseMIMEType = "application/json"
		model.ResponseSchema = &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"sentiment": {Type: genai.TypeString, Description: "positive, negative, or neutral"},
				"urgency":   {Type: genai.TypeString, Description: "high, medium, or low"},
				"category":  {Type: genai.TypeString, Description: "billing, technical, or general"},
				"keywords":  {Type: genai.TypeArray, Items: &genai.Schema{Type: genai.TypeString}},
			},
			Required: []string{"sentiment", "urgency", "category", "keywords"},
		}

		prompt := fmt.Sprintf("Analyze this support ticket. Customer: %s. Message: %s", req.Customer, req.Message)
		resp, err := model.GenerateContent(ctx, genai.Text(prompt))
		if err != nil {
			llmErr = err
			return
		}

		// Extract the JSON string from Gemini and unmarshal it directly into our Go struct
		if len(resp.Candidates) > 0 && len(resp.Candidates[0].Content.Parts) > 0 {
			jsonString := fmt.Sprintf("%v", resp.Candidates[0].Content.Parts[0])
			json.Unmarshal([]byte(jsonString), &analysisResult)
		}
	}()

	// Goroutine 2: Generate Vector Embeddings via text-embedding-004
	go func() {
		defer wg.Done()
		emModel := client.EmbeddingModel("text-embedding-004")
		res, err := emModel.EmbedContent(ctx, genai.Text(req.Message))
		if err != nil {
			embedErr = err
			return
		}
		vectorResult = res.Embedding.Values
	}()

	// Wait for both Gemini APIs to finish
	wg.Wait()

	if llmErr != nil || embedErr != nil {
		http.Error(w, "AI Processing Failed", http.StatusInternalServerError)
		return
	}

	// TODO: Save 'req', 'analysisResult', and 'vectorResult' to Supabase pgvector here.
	
	// 3. Construct Outbound Response
	responsePayload := ProcessedTicket{
		Status:    "processed",
		TicketID:  req.TicketID,
		Analysis:  analysisResult,
		VectorLen: len(vectorResult),
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	json.NewEncoder(w).Encode(responsePayload)
}
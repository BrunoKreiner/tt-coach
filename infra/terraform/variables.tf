variable "project_name" {
  description = "Base slug for all Azure resources"
  type        = string
  default     = "tt-coach-sota"
}

variable "location" {
  description = "Azure region (Switzerland North = Zurich)"
  type        = string
  default     = "switzerlandnorth"
}

variable "container_image" {
  description = "Container image URI on GitHub Container Registry (ghcr.io)"
  type        = string
  default     = "ghcr.io/brunokreiner/tischtennis-sota-api:latest"
}

variable "database_url" {
  description = "Neon or Supabase Serverless Postgres connection string (optional for stateless demo)"
  type        = string
  sensitive   = true
  default     = ""
}

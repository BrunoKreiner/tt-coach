output "api_fqdn" {
  description = "Public HTTPS endpoint for the Azure Container App"
  value       = "https://${azurerm_container_app.api.ingress[0].fqdn}"
}

output "health_check_url" {
  description = "Health probe endpoint"
  value       = "https://${azurerm_container_app.api.ingress[0].fqdn}/health"
}

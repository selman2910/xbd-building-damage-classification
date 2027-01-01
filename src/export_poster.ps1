# Exports the poster to PDF and to a PNG preview (needs Microsoft PowerPoint).
param([string]$Preview = "")
$P = Split-Path -Parent $PSScriptRoot
$n = "Muhammet_Selman_Simsek_" + (Get-Content "$P\student_no.txt").Trim() + "_Poster"
$open = @(Get-Process POWERPNT -ErrorAction SilentlyContinue).Count
$a = New-Object -ComObject PowerPoint.Application
try {
  $d = $a.Presentations.Open("$P\$n.pptx", -1, 0, 0)
  $d.SaveAs("$P\$n.pdf", 32)
  if ($Preview) { $d.Slides(1).Export($Preview, "PNG", 2800, 1575) }
  $d.Close(); "exported"
} catch { "ERR: $_" } finally { if ($open -eq 0) { $a.Quit() } }

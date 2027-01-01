# Updates the table of contents and lists in the final report and exports the PDF (needs Microsoft Word).
$P = Split-Path -Parent $PSScriptRoot
$n = "Muhammet_Selman_Simsek_" + (Get-Content "$P\student_no.txt").Trim() + "_Final_Report"
$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0
try {
  $d = $w.Documents.Open("$P\$n.docx")
  foreach ($s in -20, -21) {   # built-in TOC 1 / TOC 2, independent of the Word language
    $d.Styles.Item($s).ParagraphFormat.SpaceAfter = 2; $d.Styles.Item($s).ParagraphFormat.SpaceBefore = 0; $d.Styles.Item($s).ParagraphFormat.LineSpacingRule = 0 }
  [void]$d.Fields.Update()
  foreach ($t in $d.TablesOfContents) { $t.Update() }
  foreach ($t in $d.TablesOfFigures) { $t.Update() }
  $d.Save(); $d.ExportAsFixedFormat("$P\$n.pdf", 17)
  "pages: " + $d.ComputeStatistics(2); $d.Close($false)
} catch { "ERR: $_" } finally { $w.Quit([ref]0) }

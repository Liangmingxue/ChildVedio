# Overleaf loads this file automatically. All support files are in components/.
use Cwd qw(abs_path);
my $component_tree = abs_path('components') . '//';
my $path_separator = ($^O eq 'MSWin32') ? ';' : ':';
foreach my $search_path (qw(TEXINPUTS TFMFONTS VFFONTS T1FONTS ENCFONTS TEXFONTMAPS)) {
    $ENV{$search_path} = $component_tree . $path_separator . ($ENV{$search_path} // '');
}
$pdf_mode = 1;
$pdflatex = 'pdflatex -interaction=nonstopmode -halt-on-error %O %S';
$bibtex_use = 0;
